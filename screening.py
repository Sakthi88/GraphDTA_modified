import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.loader import DataLoader  # Updated import
from torch_geometric.nn import GINConv, global_add_pool
from Bio import PDB
from rdkit import Chem
import networkx as nx
from scipy import stats
from math import sqrt
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Utility Functions
def rmse(y, f):
    return sqrt(((y - f)**2).mean(axis=0))

def mse(y, f):
    return ((y - f)**2).mean(axis=0)

def pearson(y, f):
    return np.corrcoef(y, f)[0,1]

def spearman(y, f):
    return stats.spearmanr(y, f)[0]

def ci(y, f):
    ind = np.argsort(y)
    y, f = y[ind], f[ind]
    i, z, S = len(y)-1, 0.0, 0.0
    while i > 0:
        j = i-1
        while j >= 0:
            if y[i] > y[j]:
                z += 1
                u = f[i] - f[j]
                S += 1 if u > 0 else 0.5 if u == 0 else 0
            j -= 1
        i -= 1
    return S/z if z != 0 else 0

# Dataset Class
class TestbedDataset(InMemoryDataset):
    def __init__(self, root='data', dataset='screening', xd=None, xt=None, y=None, smile_graph=None):
        self.dataset = dataset
        self.xd = xd
        self.xt = xt
        self.y = y
        self.smile_graph = smile_graph
        self._data = None
        self._slices = None
        super(TestbedDataset, self).__init__(root, transform=None, pre_transform=None, pre_filter=None)
        if os.path.exists(self.processed_paths[0]) and xd is None:
            logger.info(f'Pre-processed data found: {self.processed_paths[0]}, loading...')
            self._data, self._slices = torch.load(self.processed_paths[0], weights_only=False)
        elif xd is not None and xt is not None and y is not None and smile_graph is not None:
            logger.info(f'Pre-processed data {self.processed_paths[0]} not found, processing...')
            self.process(xd, xt, y, smile_graph)
            self._data, self._slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            logger.info(f'Pre-processed data {self.processed_paths[0]} not found and no input data provided. Dataset initialized without processing.')

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [f'{self.dataset}.pt']

    def download(self):
        pass

    def _process(self):
        if self.xd is not None and self.xt is not None and self.y is not None and self.smile_graph is not None:
            logger.info('Processing dataset with provided inputs...')
            if not os.path.exists(self.processed_paths[0]):
                self.process(self.xd, self.xt, self.y, self.smile_graph)
        elif os.path.exists(self.processed_paths[0]):
            logger.info(f'Loading existing processed data: {self.processed_paths[0]}')
        else:
            logger.info('No input data provided and no pre-processed data found. Skipping processing.')

    def process(self, xd, xt, y, smile_graph):
        if xd is None or xt is None or y is None or smile_graph is None:
            logger.error("Cannot process dataset without xd, xt, y, and smile_graph.")
            return
        assert len(xd) == len(xt) == len(y), "Input lists must have same length"
        data_list = []
        for i in range(len(xd)):
            logger.info(f'Converting SMILES to graph: {i+1}/{len(xd)}')
            smiles = xd[i]
            target = xt[i]
            labels = y[i]
            c_size, features, edge_index = smile_graph[smiles]
            GCNData = Data(
                x=torch.Tensor(features),
                edge_index=torch.LongTensor(edge_index).transpose(1, 0),
                y=torch.FloatTensor([labels]),
                target=torch.FloatTensor([target]),
                c_size=torch.LongTensor([c_size]),
                batch=torch.full((c_size,), i, dtype=torch.long)
            )
            data_list.append(GCNData)
        os.makedirs(self.processed_dir, exist_ok=True)
        logger.info('Graph construction done. Saving to file.')
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    @property
    def slices(self):
        return self._slices

    @slices.setter
    def slices(self, value):
        self._slices = value

# GINConvNet Model
class GINConvNet(nn.Module):
    def __init__(self):
        super(GINConvNet, self).__init__()
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(81, 128),  # 78 + 3 (x, y, z coordinates)
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        ))
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(1000 * 1000, 128)  # Contact map
        self.fc3 = nn.Linear(256, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = global_add_pool(x, batch)
        x = F.relu(self.fc1(x))
        target = data.target
        target = F.relu(self.fc2(target))
        x = torch.cat([x, target], dim=1)
        x = self.fc3(x)
        return x

# Data Processing Functions
def get_sequence(pdb_file):
    if not os.path.isfile(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)
    ppb = PDB.PPBuilder()
    for pp in ppb.build_peptides(structure):
        return str(pp.get_sequence())
    return ""

def atom_features_3d(atom, mol):
    conf = mol.GetConformer()
    pos = conf.GetAtomPosition(atom.GetIdx())
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown']) +
        one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
        [atom.GetIsAromatic()] +
        [pos.x, pos.y, pos.z]
    )

def smile_to_graph_3d(smile, sdf_file):
    sdf_path = f'data/3d_structures/compounds/{sdf_file}'
    if not os.path.isfile(sdf_path):
        raise FileNotFoundError(f"SDF file not found: {sdf_path}")
    mol = Chem.MolFromMolFile(sdf_path)
    if mol is None:
        raise ValueError(f"Failed to load SDF file: {sdf_path}")
    c_size = mol.GetNumAtoms()
    features = []
    for atom in mol.GetAtoms():
        atom_feature = atom_features_3d(atom, mol)
        atom_feature[:-3] = atom_feature[:-3] / np.sum(atom_feature[:-3]) if np.sum(atom_feature[:-3]) != 0 else atom_feature[:-3]
        features.append(atom_feature)
    edges = [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in mol.GetBonds()]
    g = nx.Graph(edges).to_directed()
    edge_index = [[e1, e2] for e1, e2 in g.edges]
    return c_size, features, edge_index

def protein_contact_map(pdb_file, max_seq_len=1000):
    if not os.path.isfile(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_file)
    residues = [res for model in structure for chain in model for res in chain if PDB.is_aa(res)]
    n = min(len(residues), max_seq_len)
    contact_map = np.zeros((max_seq_len, max_seq_len))  # Fixed size
    for i in range(n):
        for j in range(i + 1, n):
            try:
                ca_i = residues[i]['CA'].get_coord()
                ca_j = residues[j]['CA'].get_coord()
                distance = np.linalg.norm(ca_i - ca_j)
                contact_map[i, j] = contact_map[j, i] = 1.0 / (1.0 + distance)
            except KeyError:
                continue
    return contact_map.flatten()[:max_seq_len * max_seq_len]

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set{allowable_set}:")
    return [x == s for s in allowable_set]

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]

# Training Function
def train(model, device, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, data.y.view(-1, 1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# Prediction Function
def predicting(model, device, loader):
    model.eval()
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()
    logger.info(f'Making predictions for {len(loader.dataset)} samples...')
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = model(data)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
    return total_labels.numpy().flatten(), total_preds.numpy().flatten()

# Main Pipeline
def main():
    os.makedirs('data', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/3d_structures/proteins', exist_ok=True)
    os.makedirs('data/3d_structures/compounds', exist_ok=True)

    # Step 1: Extract Protein Sequences
    logger.info("Extracting protein sequences...")
    pdb_files = ['data/3d_structures/proteins/1MF4.pdb', 'data/3d_structures/proteins/1CVO.pdb']
    sequences = []
    for pdb in pdb_files:
        try:
            seq = get_sequence(pdb)
            if not seq:
                logger.warning(f"Empty sequence for {pdb}")
            sequences.append(seq)
        except FileNotFoundError as e:
            logger.error(f"Error: {e}")
            logger.error("Please ensure PDB files (1MF4.pdb, 1CVO.pdb) are in data/3d_structures/proteins/")
            return
    df_proteins = pd.DataFrame({
        'protein': ['1MF4.pdb', '1CVO.pdb'],
        'target_sequence': sequences
    })
    df_proteins.to_csv('data/proteins.csv', index=False)
    logger.info('proteins.csv created')

    # Step 2: Generate Screening Data
    logger.info("Generating screening data...")
    if not os.path.isfile('data/affinity_dataset_cleaned.csv'):
        logger.error("Error: affinity_dataset_cleaned.csv not found in data/")
        return
    df_affinity = pd.read_csv('data/affinity_dataset_cleaned.csv')
    logger.info("Affinity dataset content:")
    logger.info(df_affinity)
    df_proteins = pd.read_csv('data/proteins.csv')
    logger.info("Proteins dataset content:")
    logger.info(df_proteins)
    sdf_smiles = {
        '8-C-Galactosylluteolin.sdf': 'C1=CC(=C(C=C1C2=CC(=O)C3=C(O2)C(=C(C=C3O)O)[C@H]4[C@@H]([C@H]([C@H]([C@H](O4)CO)O)O)O)O)O',
        'Araliasaponin V.sdf': 'CC1(CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)OC6C(C(C(C(O6)CO)O)OC7C(C(C(C(O7)CO)O)O)O)OC8C(C(C(C(O8)CO)O)O)O)C)C)C2C1)C)C(=O)OC9C(C(C(C(O9)CO)O)O)O)C'
    }
    logger.info("SDF-SMILES mapping: %s", sdf_smiles)
    for sdf_file in sdf_smiles.keys():
        sdf_path = f'data/3d_structures/compounds/{sdf_file}'
        if not os.path.isfile(sdf_path):
            logger.warning(f"{sdf_file} not found in data/3d_structures/compounds/")
    protein_seq = {k.lower(): v for k, v in zip(df_proteins['protein'], df_proteins['target_sequence'])}
    logger.info("Protein sequence mapping: %s", protein_seq)
    data = []
    for _, row in df_affinity.iterrows():
        compound = row['ligand']
        protein = row['protein'].lower()
        affinity = row['affinity']
        smiles = sdf_smiles.get(compound, '')
        sequence = protein_seq.get(protein, '')
        logger.info(f"Processing: compound={compound}, protein={protein}, affinity={affinity}, smiles={smiles}, sequence={sequence[:10]}...")
        if smiles and sequence:
            data.append([smiles, sequence, affinity])
        else:
            logger.warning(f"Skipping {compound}/{protein} due to missing SMILES or sequence")
    if not data:
        logger.error("No valid data to process. Check affinity_dataset_cleaned.csv and file mappings.")
        return
    df = pd.DataFrame(data, columns=['compound_iso_smiles', 'target_sequence', 'affinity'])
    df.to_csv('data/screening_data.csv', index=False)
    logger.info('screening_data.csv created')

    # Step 3: Create PyTorch Geometric Dataset
    logger.info("Creating PyTorch Geometric dataset...")
    df = pd.read_csv('data/screening_data.csv')
    compounds = list(df['compound_iso_smiles'])
    prots = list(df['target_sequence'])
    affinity = list(df['affinity'])
    sdf_map = {
        'C1=CC(=C(C=C1C2=CC(=O)C3=C(O2)C(=C(C=C3O)O)[C@H]4[C@@H]([C@H]([C@H]([C@H](O4)CO)O)O)O)O)O': '8-C-Galactosylluteolin.sdf',
        'CC1(CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)OC6C(C(C(C(O6)CO)O)OC7C(C(C(C(O7)CO)O)O)O)OC8C(C(C(C(O8)CO)O)O)O)C)C)C2C1)C)C(=O)OC9C(C(C(C(O9)CO)O)O)O)C': 'Araliasaponin V.sdf'
    }
    logger.info("SDF map: %s", sdf_map)
    pdb_map = {get_sequence(p).lower(): p for p in pdb_files}
    logger.info("PDB map: %s", pdb_map)
    compound_iso_smiles = set(compounds)
    smile_graph = {}
    for smile in compound_iso_smiles:
        sdf_file = sdf_map.get(smile, '')
        logger.info(f"Processing SMILES: {smile}, mapped to SDF: {sdf_file}")
        try:
            g = smile_to_graph_3d(smile, sdf_file)
            smile_graph[smile] = g
            logger.info(f'Processed SMILES: {smile}, c_size: {g[0]}, features_shape: {np.array(g[1]).shape}')
        except Exception as e:
            logger.error(f"Error processing SMILES {smile}: {e}")
            return
    XT = []
    for prot in prots:
        try:
            XT.append(protein_contact_map(pdb_map[prot.lower()]))
        except Exception as e:
            logger.error(f"Error processing protein {prot}: {e}")
            return
    compounds, prots, affinity = np.asarray(compounds), np.asarray(XT), np.asarray(affinity)
    # Initialize dataset without processing
    dataset = TestbedDataset(root='data', dataset='screening')
    if dataset.data is None:
        logger.info("No pre-processed data found. Processing dataset...")
        dataset = TestbedDataset(root='data', dataset='screening', xd=compounds, xt=prots, y=affinity, smile_graph=smile_graph)
    logger.info('screening.pt created')

    # Step 4: Train or Load Model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = GINConvNet().to(device)
    model_file_name = 'model_GINConvNet_davis.model'
    if os.path.isfile(model_file_name):
        logger.info(f'Loading pre-trained model: {model_file_name}')
        model.load_state_dict(torch.load(model_file_name, weights_only=True))
    else:
        logger.info('Training new model...')
        train_loader = DataLoader(dataset, batch_size=1, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()
        for epoch in range(100):
            loss = train(model, device, train_loader, optimizer, criterion)
            logger.info(f'Epoch {epoch+1}/100, Loss: {loss:.4f}')
        torch.save(model.state_dict(), model_file_name)
        logger.info(f'Model saved to {model_file_name}')

    # Step 5: Predict
    logger.info("Making predictions...")
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    G, P = predicting(model, device, test_loader)
    df_results = pd.read_csv('data/screening_results1.csv')
    df_results['predicted_affinity'] = P
    df_results.to_csv('data/screening_results1.csv', index=False)
    logger.info('Predictions saved to data/screening_results1.csv')
    print(df_results['predicted_affinity'].describe())  # Check statistics of predicted values

    # Step 6: Evaluate Predictions
    logger.info("Evaluating predictions...")
    rmse_value = rmse(G, P)
    logger.info(f'RMSE: {rmse_value:.4f}')

    # Check if ground truth or predictions are constant
    if np.std(G) == 0 or np.std(P) == 0:
        logger.warning("Ground truth or predictions are constant; correlation coefficients are undefined.")
    else:
        pearson_value = pearson(G, P)
        spearman_value = spearman(G, P)
        logger.info(f'Pearson correlation: {pearson_value:.4f}')
        logger.info(f'Spearman correlation: {spearman_value:.4f}')

if __name__ == "__main__":
    main()