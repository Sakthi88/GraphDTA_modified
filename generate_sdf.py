import os
import re
from rdkit import Chem
from rdkit.Chem import AllChem
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def sanitize_filename(name):
    """Convert compound name to a valid filename by replacing invalid characters and truncating."""
    name = re.sub(r'[^\w\-]', '_', name)  # Replace invalid chars with underscore
    name = name[:50]  # Truncate to 50 characters to avoid filesystem issues
    return name

def generate_sdf(smiles, output_sdf, max_attempts=3):
    try:
        logger.info(f"Generating SDF for SMILES: {smiles}")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.error(f"Failed to parse SMILES: {smiles}")
            return False
        mol = Chem.AddHs(mol)
        # Try embedding with different random seeds
        for attempt in range(max_attempts):
            logger.info(f"Attempt {attempt + 1}/{max_attempts} to embed molecule")
            if AllChem.EmbedMolecule(mol, randomSeed=attempt + 1) == 0:
                logger.info("Embedding successful")
                break
        else:
            logger.error("Failed to embed molecule after %d attempts", max_attempts)
            return False
        # Optimize with MMFF
        if AllChem.MMFFOptimizeMolecule(mol) != 0:
            logger.warning("MMFF optimization failed, proceeding with unoptimized structure")
        # Write SDF
        os.makedirs(os.path.dirname(output_sdf), exist_ok=True)
        writer = Chem.SDWriter(output_sdf)
        writer.write(mol)
        writer.close()
        # Validate SDF
        mol_check = Chem.MolFromMolFile(output_sdf)
        if mol_check is None:
            logger.error(f"Generated SDF file is invalid: {output_sdf}")
            return False
        logger.info(f"Successfully generated and validated SDF: {output_sdf}")
        return True
    except Exception as e:
        logger.error(f"Error generating SDF for {output_sdf}: {e}")
        return False

def main():
    compounds = {
        '(3b,16a,20R)-3,16,20,22,25-Pentahydroxy-5-cucurbiten-11-one 3-[rhamnosyl-(1->4)-[glucosyl-(1->6)]-glucoside]': 'CC1C(C(C(C(O1)OC2C(OC(C(C2O)O)OC3CCC4C(=CCC5C4(C(=O)CC6(C5(CC(C6C(C)(C(CCC(C)(C)O)O)O)O)C)C)C)C3(C)C)COC7C(C(C(C(O7)CO)O)O)O)O)O)O',
        '(3b,5b,22a,25R)-Furostane-22-methoxy-3,26-diol 3-[glucosyl-(1->2)-glucoside] 26-glucoside': 'CC1C2C(CC3C2(CCC4C3CCC5C4(CCC(C5)OC6C(C(C(C(O6)CO)O)O)OC7C(C(C(C(O7)CO)O)O)O)C)C)OC1(CCC(C)COC8C(C(C(C(O8)CO)O)O)O)OC',
        '(Z)-15-Oxo-11-eicosenoic acid': 'CCCCCC(=O)CC/C=C/CCCCCCCCCC(=O)O',
        '2,2-Dibutyl-3-(4-methoxyphenyl)-4-methyl-2H-1-benzopyran-7-ol acetate': 'CCCCC1(C(=C(C2=C(O1)C=C(C=C2)OC(=O)C)C)C3=CC=C(C=C3)OC)CCCC',
        '28-[Glucosyl-(1->6)-glucosyl]oleanolic acid 3-arabinoside': 'CC1(CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)OC6C(C(C(CO6)O)O)O)C)C)C2C1)C)C(=O)OC7C(C(C(C(O7)COC8C(C(C(C(O8)CO)O)O)O)O)O)O)C',
        '2-Dehydro-3-deoxy-D-glucarate': 'C([C@@H]([C@@H](C(=O)O)O)O)C(=O)C(=O)O',
        '5-Hydroxy-7-(4-hydroxyphenyl)-1-phenyl-3-heptanone': 'C1=CC=C(C=C1)CCC(=O)CC(CCC2=CC=C(C=C2)O)O',
        '6-Demethoxycapillarisin': 'C1=CC(=CC=C1O)OC2=CC(=O)C3=C(C=C(C=C3O2)O)O',
        '8-C-Galactosylluteolin': 'C1=CC(=C(C=C1C2=CC(=O)C3=C(O2)C(=C(C=C3O)O)[C@H]4[C@@H]([C@H]([C@H]([C@H](O4)CO)O)O)O)O)O',
        '9-HOTE': 'CC/C=C\CC/C=C/C=C(\CCCCCCCC(=O)O)/O',
        'Acetyljujuboside B': 'CC1C(C(C(C(O1)OC2C(C(COC2OC3CCC4(C5CCC6C7C(CC(OC78CC6(C5(CCC4C3(C)C)C)CO8)C=C(C)C)(C)O)C)O)OC9C(C(C(C(O9)COC(=O)C)O)O)OC1C(C(C(CO1)O)O)O)O)O)O',
        'all-trans-heptaprenyl diphosphate': 'CC(=CCC/C(=C/CC/C(=C/CC/C(=C/CC/C(=C/CC/C(=C/CC/C(=C/COP(=O)(O)OP(=O)(O)O)/C)/C)/C)/C)/C)/C)C',
        'alpha-Zearalanol': 'C[C@H]1CCC[C@@H](CCCCCC2=C(C(=CC(=C2)O)O)C(=O)O1)O',
        'Araliasaponin V': 'CC1(CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)OC6C(C(C(C(O6)CO)O)OC7C(C(C(C(O7)CO)O)O)O)OC8C(C(C(C(O8)CO)O)O)O)C)C)C2C1)C)C(=O)OC9C(C(C(C(O9)CO)O)O)O)C',
        'Arvensoside A': 'C[C@]12CC[C@@H](C([C@@H]1CC[C@@]3([C@@H]2CC=C4[C@]3(CC[C@@]5([C@H]4CC(CC5)(C)C)C(=O)O[C@H]6[C@@H]([C@H]([C@@H]([C@H](O6)CO)O)O)O)C)C)(C)C)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O[C@H]8[C@@H]([C@H]([C@H]([C@H](O8)CO)O)O)O)O',
        'Asiaticoside': 'C[C@@H]1CC[C@@]2(CC[C@@]3(C(=CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(C[C@H]([C@@H]([C@@]5(C)CO)O)O)C)C)[C@@H]2[C@H]1C)C)C(=O)O[C@H]6[C@@H]([C@H]([C@@H]([C@H](O6)CO[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O[C@H]8[C@@H]([C@@H]([C@H]([C@@H](O8)C)O)O)O)O)O)O)O)O',
        'Avenacin B-2': 'C[C@]12CC[C@@H](C([C@@H]1CC[C@@]3([C@@H]2C[C@@H]4[C@]5([C@]3(C[C@@H]([C@@]6([C@H]5C[C@@]([C@H](C6)OC(=O)C7=CC=CC=C7)(C)C=O)C)O)C)O4)C)(C)C)O[C@H]8[C@@H]([C@H]([C@H](CO8)O[C@H]9[C@@H]([C@H]([C@@H]([C@H](O9)CO)O)O)O)O)O[C@H]1[C@@H]([C@H]([C@@H]([C@H](O1)CO)O)O)O',
        'AzII': 'CC1=C(C(=O)CC(O1)O[C@@H]2CC(C[C@@H]3[C@]2(CC[C@@]4(C3=CC[C@H]5[C@]4(CC[C@@H]6[C@@]5(CC[C@@H]([C@]6(C)CO)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)C(=O)O)O)O)O[C@H]8[C@@H]([C@H]([C@@H]([C@H](O8)C(=O)O)O)O)O[C@H]9[C@@H]([C@H]([C@@H]([C@H](O9)CO)O)O)O)C)C)C)C)(C)C)O',
        'Caffeic acid': 'C1=CC(=C(C=C1/C=C/C(=O)O)O)O',
        'Camelliasaponin A1': 'C\\C=C(\\C)C(=O)OC1CC(C)(C)CC2C3=CCC4C5(C)CCC(OC6OC(C(OC7OCC(O)C(O)C7OC7OC(CO)C(O)C(O)C7O)C(O)C6OC6OC(CO)C(O)C(O)C6O)C(O)=O)C(C)(C)C5CCC4(C)C3(C)CC(O)C12CO',
        'Canrenone': 'C[C@]12CCC(=O)C=C1C=C[C@@H]3[C@@H]2CC[C@]4([C@H]3CC[C@@]45CCC(=O)O5)C',
        'Capsianoside VI': 'CC1C(C(C(C(O1)OCC2C(C(C(C(O2)OC3C(C(OC(C3O)OC/C(=C/CC/C(=C\\CC/C(=C/CCC(C)(C=C)OC4C(C(C(C(O4)CO)O)O)O)/C)/C)/C)C)O)O)O)O)O)O)O',
        'Chlorogenic acid': 'C1[C@H]([C@H]([C@@H](C[C@@]1(C(=O)O)O)OC(=O)/C=C/C2=CC(=C(C=C2)O)O)O)O',
        'Codeine-6-glucuronide': 'CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)O[C@H]3[C@H](C=C4)O[C@H]6[C@@H]([C@H]([C@@H]([C@H](O6)C(=O)O)O)O)O',
        'Colnelenic acid': 'CC/C=C\\C/C=C\\C=C\\O/C=C/CCCCCCC(=O)O',
        'Cyclopassifloside III': 'CC(C)C(CCC(C)C1CCC2(C1(CCC34C2CCC5C3(C4)C(CC(C5(C)C(=O)OC6C(C(C(C(O6)CO)O)O)O)O)O)C)C)(COC7C(C(C(C(O7)CO)O)O)O)O',
        'G-418': 'C[C@H]([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)O[C@@H]2[C@H](C[C@H]([C@@H]([C@H]2O)O[C@@H]3[C@@H]([C@H]([C@@](CO3)(C)O)NC)O)N)N)N)O)O)O',
        'Ganoderic acid H': 'CC(CC(=O)CC(C)C(=O)O)C1CC(=O)C2(C1(C(C(=O)C3=C2C(=O)CC4C3(CCC(C4(C)C)O)C)OC(=O)C)C)C',
        'Geranylfarnesyl diphosphate': 'CC(=CCC/C(=C/CC/C(=C/CC/C(=C/CC/C(=C/COP(=O)(O)OP(=O)(O)O)/C)/C)/C)/C)C',
        'Ginsenoside III': 'CC(=C)C(=O)CCC(C)(C1CCC2(C1C(CC3C2(CCC4C3(CCC(C4(C)C)OC5C(C(C(C(O5)CO)O)O)OC6C(C(C(C(O6)CO)O)O)O)C)C)O)C)OC7C(C(C(C(O7)CO)O)O)O',
        'Ginsenoside M6a': 'CC1(C2CCC3(C(C2(CCC1OC4C(C(C(C(O4)CO)O)O)OC5C(C(C(C(O5)CO)O)O)O)C)CC(C6C3(CCC6C(C)(C/C=C/C(C)(C)O)OC7C(C(C(C(O7)CO)O)O)O)C)O)C)C',
        'Goyaglycoside h': 'CC(C1CCC2(C1(CCC3(C2CC=C4C3CCC(C4(C)C)OC5C(C(C(C(O5)COC6C(C(C(C(O6)CO)O)O)O)O)O)O)C)C)C)C(C(C(=O)C(C)(C)O)O)O',
        'Gypenoside XXV': 'CC(=CCC[C@@](CO[C@H]1[C@@H]([C@H]([C@@H]([C@H](O1)CO)O)O)O)([C@H]2CC[C@@]3([C@@H]2CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(CC[C@@H](C5(C)C)O[C@H]6[C@@H]([C@H]([C@H](CO6)O)O)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O)C=O)C)C)O)C',
        'Hoduloside VI': 'CC1(C2CCC3(C(C2(CCC1OC4C(C(C(CO4)O)O)O)C)CCC5C3(CC(=O)C5C(C)(C/C=C/C(C)(C)O)O)COC6C(C(C(C(O6)CO)O)O)O)C)C',
        'Hoduloside X': 'CC1C(C(C(C(O1)OC2C(C(COC2OC3CCC4(C5CCC6C(C(=O)CC6(C5(CCC4C3(C)C)C)COC7C(C(C(C(O7)CO)O)O)O)C(C)(C/C=C/C(C)(C)O)O)C)O)O)OC8C(C(C(C(O8)CO)O)O)O)O)O',
        'Lankamycin': 'C[C@@H]1C[C@@H]([C@H]([C@@H](O1)O[C@H]2[C@H](C[C@](C(=O)[C@@H]([C@H]([C@H]([C@H](OC(=O)[C@@H]([C@H]([C@@H]2C)O[C@H]3C[C@@]([C@@H]([C@@H](O3)C)OC(=O)C)(C)OC)C)[C@@H](C)[C@H](C)O)C)OC(=O)C)C)(C)O)C)O)OC',
        'LPA': 'CCCCCCCCCCCCCCCCC(=O)O[C@H](CO)COP(=O)(O)O',
        'Luteolin 4\'-O-glucoside': 'C1=CC(=C(C=C1C2=CC(=O)C3=C(C=C(C=C3O2)O)O)O)O[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O',
        'Majoroside F6': 'CC1OC(OC2C(O)C(O)C(CO)OC2OC3CC4(C)C(CC(O)C5C(CCC45C)C(C)(C\\C=C\\C(C)(C)O)OC6OC(CO)C(O)C(O)C6O)C7(C)CCC(O)C(C)(C)C37)C(O)C(O)C1O',
        'Matesaponin 2': 'CC1CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)OC6C(C(C(CO6)O)OC7C(C(C(C(O7)CO)O)O)O)OC8C(C(C(C(O8)C)O)O)O)C)C)C2C1C)C)C(=O)OC9C(C(C(C(O9)CO)O)O)O',
        'Matesaponin 3': 'C[C@@H]1CC[C@@]2(CC[C@@]3(C(=CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(CC[C@@H](C5(C)C)O[C@H]6[C@@H]([C@H]([C@H](CO6)O)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O)O)C)C)[C@@H]2[C@H]1C)C)C(=O)O[C@H]8[C@@H]([C@H]([C@@H]([C@H](O8)CO[C@H]9[C@@H]([C@H]([C@@H]([C@H](O9)CO)O)O)O)O)O)O',
        'Nostopeptolide A2': 'CCCC(=O)N[C@@H](C(C)C)C(=O)N[C@H]1COC(=O)[C@@H]2CCCN2C(=O)[C@@H](NC(=O)[C@@H](NC(=O)CNC(=O)[C@@H](NC(=O)CC(=O)[C@@H](NC(=O)[C@@H]3C[C@@H](CN3C1=O)C)CC(C)C)CC(C)C)CC(=O)N)CC4=CC=C(C=C4)O',
        'Oleanolic acid 3-[rhamnosyl-(1->4)-glucosyl-(1->6)-glucoside]': 'CC1C(C(C(C(O1)OC2C(OC(C(C2O)O)OCC3C(C(C(C(O3)OC4CCC5(C(C4(C)C)CCC6(C5CC=C7C6(CCC8(C7CC(CC8)(C)C)C(=O)O)C)C)C)O)O)O)CO)O)O)O',
        'Phaseoluside A': 'CC1(CC2C3=CCC4C5(CCC(C(C5CCC4(C3(CCC2(C(C1)O)C)C)C)(C)CO)OC6C(C(C(C(O6)CO)OC7C(C(C(C(O7)CO)O)O)O)OC8C(C(C(C(O8)CO)O)O)O)O)C)C',
        'Quercetin 3-(4\'\'-acetylrhamnoside) 7-rhamnoside': 'CC1C(C(C(C(O1)OC2=CC(=C3C(=C2)OC(=C(C3=O)OC4C(C(C(C(O4)C)OC(=O)C)O)O)C5=CC(=C(C=C5)O)O)O)O)O)O',
        'Quercetin 3,7-dirhamnoside': 'C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC2=CC(=C3C(=C2)OC(=C(C3=O)O[C@H]4[C@@H]([C@@H]([C@H]([C@@H](O4)C)O)O)O)C5=CC(=C(C=C5)O)O)O)O)O)O',
        'Quercetin 3-rhamnoside-7-glucoside': 'C[C@H]1[C@@H]([C@H]([C@@H]([C@@H](O1)OC2=C(OC3=CC(=CC(=C3C2=O)O)O[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O)C5=CC(=C(C=C5)O)O)O)O)O',
        'Quercitrin': 'C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O',
        'Quinic acid': 'C1[C@H](C([C@@H](CC1(C(=O)O)O)O)O)O',
        'Quinquenoside IV': 'CC(=CCCC(C)(C1CCC2(C1C(CC3C2(C(C=C4C3(CCC(C4(C)C)OC5C(C(C(C(O5)CO)O)O)OC6C(C(C(C(O6)CO)O)O)O)C)O)C)O)C)OC7C(C(C(C(O7)COC8C(C(C(C(O8)CO)O)O)O)O)O)O)C',
        'rhodexin A': 'C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)O[C@H]2CC[C@]3([C@@H](C2)CC[C@@H]4[C@@H]3[C@@H](C[C@]5([C@@]4(CC[C@@H]5C6=CC(=O)OC6)O)C)O)C)O)O)O',
        'Saponin D': 'CC1C(C(C(C(O1)OC2C(C(C(OC2OC3CCC4(C5CCC6C7C(CC(OC78CC6(C5(CCC4C3(C)C)C)CO8)C=C(C)C)(C)OC9C(C(C(C(O9)C)O)O)O)C)CO)O)O)O)O)O',
        'Saponin E': 'CC1C(C(C(C(O1)OC2C(C(OC(C2O)OC3CCC4(C5CCC(C6(C5(CCC4C3(C)C)C)CC(=O)OC6)C7C(O7)(C)CC(C=C(C)C)O)C)CO)O)O)O)O',
        'Soyasaponin V': 'CC1(CC2C3=CCC4C5(CCC(C(C5CCC4(C3(CCC2(C(C1)O)C)C)C)(C)CO)OC6C(C(C(C(O6)C(=O)O)O)O)OC7C(C(C(C(O7)CO)O)O)OC8C(C(C(C(O8)CO)O)O)O)C)C',
        'Sterculic acid': 'CCCCCCCCC1=C(C1)CCCCCCCC(=O)O',
        'Syringic acid': 'COC1=CC(=CC(=C1O)OC)C(=O)O',
        'Thalicoside A': 'C[C@@H]([C@H]1[C@H](C[C@@]2([C@@]1(CC[C@]34[C@@H]2CC[C@@H]5[C@]3(C4)CC[C@@H]([C@@]5(C)CO[C@H]6[C@@H]([C@H]([C@@H]([C@H](O6)CO)O)O)O)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O)C)C)O)[C@H](CC=C(C)C)O',
        'Tomatoside A': 'C[C@H]1[C@H]2[C@H](C[C@@H]3[C@@]2(CC[C@H]4[C@H]3CC[C@@H]5[C@@]4(CC[C@@H](C5)O[C@H]6[C@@H]([C@H]([C@H]([C@H](O6)CO)O[C@H]7[C@@H]([C@H]([C@@H]([C@H](O7)CO)O)O)O[C@H]8[C@@H]([C@H]([C@@H]([C@H](O8)CO)O)O)O)O)O)C)C)O[C@@]1(CC[C@H](C)CO[C@H]9[C@@H]([C@H]([C@@H]([C@H](O9)CO)O)O)O)O',
        'Trigofoenoside E1': 'CC1C2C(CC3C2(CCC4C3CC=C5C4(CCC(C5)OC6C(C(C(C(O6)CO)OC7C(C(C(CO7)O)O)O)O)OC8C(C(C(C(O8)C)O)O)O)C)C)OC1(CCC(C)COC9C(C(C(C(O9)CO)O)O)O)OC',
        'Trigofoenoside F': 'CC1C2C(CC3C2(CCC4C3CC=C5C4(CCC(C5)OC6C(C(C(C(O6)COC7C(C(C(C(O7)CO)O)O)OC8C(C(C(C(O8)C)O)O)O)O)O)O)C)C)OC1(CCC(C)COC9C(C(C(C(O9)CO)O)O)O)O',
        'Valdiate': 'CC1CCC2C1C(OC=C2COC(=O)C)OC(=O)CC(C)C',
        'Vinaginsenoside R2': 'CC(=O)OCC1C(C(C(C(O1)OC2CC3(C(CC(C4C3(CCC4C5(CCC(O5)C(C)(C)O)C)C)O)C6(C2C(C(CC6)O)(C)C)C)C)OC7C(C(C(CO7)O)O)O)O)O',
        'Vinaginsenoside R5': 'CC1(C(CCC2(C1C(CC3(C2CC(C4C3(CCC4C5(CCC(O5)C(C)(C)O)C)C)O)C)OC6C(C(C(C(O6)CO)O)O)OC7C(C(C(CO7)OC8C(C(C(C(O8)CO)O)O)O)O)O)C)O)C',
        'VPGPR Enterostatin': 'CC(C)[C@@H](C(=O)N1CCC[C@H]1C(=O)NCC(=O)N2CCC[C@H]2C(=O)N[C@@H](CCCN=C(N)N)C(=O)O)N',
        'Zn-Bacterio-chlorophyll a': 'CC[C@@H]1[C@H](C2=CC3=C(C(=C([N-]3)C=C4[C@H]([C@@H](C(=N4)C5=C6C(=C(C(=CC1=N2)[N-]6)C)C(=O)[C@@H]5C(=O)OC)CCC(=O)OC/C=C(\\C)/CCC[C@H](C)CCC[C@H](C)CCCC(C)C)C)C)C(=O)C)C.[Zn+2]'
    }
    output_dir = 'data/3d_structures/compounds'
    for compound_name, smiles in compounds.items():
        sanitized_name = sanitize_filename(compound_name)
        output_path = os.path.join(output_dir, f"{sanitized_name}.sdf")
        logger.info(f"Processing compound: {compound_name}")
        if not generate_sdf(smiles, output_path):
            logger.error(f"Failed to generate SDF for {compound_name}")
        else:
            logger.info(f"SDF generated for {compound_name}: {output_path}")

if __name__ == "__main__":
    main()