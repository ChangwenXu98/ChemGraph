import sys
sys.path.insert(0, "/home/changwex/turbo/projects/ChemGraph")

from copy import deepcopy
from matplotlib import pyplot as plt
from matplotlib import rcParams
import pandas as pd
from math import e
from chemgraph.utils.utils_dreams import *
from ase import Atoms, Atom
from langchain.agents import tool
from langchain_core.tools import BaseTool
from langchain_anthropic import ChatAnthropic
from langchain_openai import AzureChatOpenAI
from pydantic import BaseModel, Field

from langchain_core.callbacks import (
    CallbackManagerForToolRun,
    AsyncCallbackManagerForToolRun,
)

import os 
from typing import Annotated, Dict, Literal, Optional, Sequence, Tuple, Any, List
import numpy as np
from ase.lattice.cubic import FaceCenteredCubic
import ast
import re
import io
from ase.io import read, write
from ase.calculators.espresso import Espresso, EspressoProfile
from ase.eos import calculate_eos,EquationOfState
from ase.units import kJ
from ase.filters import ExpCellFilter
from ase.optimize import BFGS, FIRE
from ase.io.trajectory import Trajectory
from ase.io.lammpsdata import write_lammps_data
from ase.build import bulk, surface, add_adsorbate
import ase.build
from ase import Atoms
import subprocess
import time
from pysqa import QueueAdapter
import json
import pandas as pd
import sqlite3
from filecmp import cmp
import contextlib
from autocat.surface import generate_surface_structures
from autocat.adsorption import get_adsorption_sites, get_adsorbate_height_estimate
from chemgraph import var

YourWorkingDir = "/home/changwex/turbo/projects/ChemGraph/out"

@tool
def init_structure_data(
    element: Annotated[str, "Element symbol"],
    lattice: Annotated[str, "Lattice type. Must be one of sc, fcc, bcc, tetragonal, bct, hcp, rhombohedral, orthorhombic, mcl, diamond, zincblende, rocksalt, cesiumchloride, fluorite or wurtzite."],
    a: Annotated[float, "Lattice constant"],
    b: Annotated[float, "Lattice constant. If only a and b is given, b will be interpreted as c instead."] = None,
    c: Annotated[float, "Lattice constant"] = None,
) -> Annotated[str, "Path of the saved initial structure data file."]:
    """Create single element bulk initial structure based on composite, crystal lattice, lattice info, save to the working dir, and return filename."""
    WORKING_DIRECTORY = YourWorkingDir
    os.makedirs(WORKING_DIRECTORY, exist_ok=True)
    atoms = bulk(element, lattice, a=a, b=b, c=c, cubic=True)
    # atoms *= (2, 2, 2)

    # atoms.set_cell(atoms.cell * 0.95, scale_atoms=True)

    # write_lammps_data(os.path.join(WORKING_DIRECTORY, f'{element}.data'), atoms, masses=True)
    
    # return f"Initial structure data is created named {element}.data"
    
    # save the atoms into working dir
    saveDir = os.path.join(WORKING_DIRECTORY, f"{element}-{lattice}.xyz")
    write(saveDir, atoms)
    # time.sleep(60)
    return f"Created atoms saved in {saveDir}"

@tool
def find_pseudopotential(
    element: Annotated[str, "Element symbol"]
) -> str:
    """Return the pseudopotential file path for given element symbol."""
    spList = []
    pseudo_dir = "/nfs/turbo/coe-venkvis/ziqiw-turbo/PseudoPotentials/sssp"
    if pseudo_dir is None:
        print("find_pseudopotential tool faulty! please terminate the calculation!")
        while 1:
            time.sleep(60)

    for roots, dirs, files in os.walk(f"{pseudo_dir}"):
        for file in files:
            # match element name case-insensitively against '<el>_...' or '<el>.ext'
            if element.lower() == file.split('_')[0].lower() or element.lower() == file.split('.')[0].lower():
                spList.append(file)

    if len(spList) > 0:
        ans = f"The pseudopotential file for {element} is:\n"
        for sp in spList:
            ans += f"{sp}\n"
        ans += f"under {pseudo_dir}"
        return ans
    else:
        return f"Could not find pseudopotential for {element}"

@tool
def write_QE_script_w_ASE(
    listofElements: Annotated[List[str], "List of distinct element symbols in the unit cell"],
    ppfiles: Annotated[List[str], "List of pseudopotential files in the order of the elements"],
    filename: Annotated[str, "Name of the Quantum Espresso input file, end with .pwi"],
    inputAtomsDir: Annotated[str, "Directory of the input Atoms object (i.e. traj or xyz), or the name of the job that contains the relaxed structure (xxxx.pwi)"],
    ensembleCalculation: Annotated[bool, "Whether this calculation is ensemble calculation"],
    calculation: Annotated[str, "Type of calculation to perform, e.g. 'scf', 'relax', or 'ensemble'. Set to 'ensemble' when running ensemble calculation"],
    restart_mode: Annotated[Literal['from_scratch', 'restart'], "Restart mode"],
    prefix: Annotated[str, "Prefix for the output files"],
    disk_io: Annotated[Literal['none', 'minimal', 'nowf', 'low', 'medium', 'high'], "Disk I/O level"],
    ibrav: Annotated[int, "Bravais-lattice index. Optional only if space_group is set."],
    nat: Annotated[int, "Number of atoms in the unit cell"],
    ntyp: Annotated[int, "Number of atom types in the unit cell"],
    ecutwfc: Annotated[float, "kinetic energy cutoff (Ry) for wavefunctions, typically between 30-100 Ry"],
    ecutrho: Annotated[float, "Kinetic energy cutoff (Ry) for charge density and potential. typically ecutwfc*4"],
    occupations: Annotated[Literal['smearing', 'tetrahedra', 'tetrahedra_lin', 'tetrahedra_opt', 'fixed', 'from_input'], "Occupation type"],
    smearing: Annotated[Literal['gaussian', 'methfessel-paxton', 'marzari-vanderbilt', 'fermi-dirac'], "Smearing type, please start with methfessel-paxton first"],
    degauss: Annotated[float, "value of the gaussian spreading (Ry) for brillouin-zone integration in metals."],
    conv_thr: Annotated[float, "Convergence threshold for self-consistent loop"],
    electron_maxstep: Annotated[int, "Maximum number of SCF iterations"],
    kspacing: Annotated[float, "K-point spacing (in Angstrom^-1)"],
    input_dft: Annotated[Literal['LDA', 'PBE', 'BEEF-vdW'], "DFT functional. You'll be told which functional to use"],
    ready_to_run_job: Annotated[bool, "True if the job is intended to be run directly without further modification, False if this file is intended to be used to generate other files"] = False,
    additional_input: Annotated[Dict[str, Any], "Additional input parameters to be added to the input script. Should be in the format of a flat dict, {'input_parameter_1': parameter_1, 'input_parameter_2': parameter_2, ...}, parameter_x remain in their native type, str, float, bool, etc. Do not use unless you know what you are doing."] = {},
) -> str:
    """
    Write a Quantum Espresso input script using ASE. Bool values have no quotes.
    For smearing start with methfessel-paxton. For ecutwfc choose between 30-100 Ry.
    When asked to run ensemble calculation, set calculation to 'ensemble'.
    """
    # Respect original assertions and logic
    assert isinstance(additional_input, dict), "additional_input must be a dictionary"

    if ensembleCalculation:
        assert calculation == 'ensemble', "When running ensemble calculation, please set calculation to 'ensemble'"

    if calculation == 'ensemble':
        assert inputAtomsDir.endswith('.pwi'), "inputAtomsDir must be a .pwi file with relaxed structure when running ensemble calculation with BEEF-vdW functional"
        assert input_dft == 'BEEF-vdW', "input_dft must be 'BEEF-vdW' when running ensemble calculation"

    # original code force-sets disk_io
    disk_io = 'none'

    # assemble the pseudopotentials dict from the list of elements and pseudopotentials
    pseudopotentials: Dict[str, str] = {}
    for element, pseudo in zip(listofElements, ppfiles):
        if not os.path.exists(os.path.join("/nfs/turbo/coe-venkvis/ziqiw-turbo/PseudoPotentials/sssp", pseudo)):
            return f"Invalid pseudopotential file: {pseudo}. Make sure to supply the correct pseudopotential file name."
        pseudopotentials[element] = pseudo

    WORKING_DIRECTORY = YourWorkingDir
    DirOfInterests = WORKING_DIRECTORY.split('/')[-1]

    tmpinputAtomsDir = inputAtomsDir
    try:
        if not inputAtomsDir.startswith(DirOfInterests) and not inputAtomsDir.startswith(f'./{DirOfInterests}') and not inputAtomsDir.startswith('/nfs'):
            inputAtomsDir = os.path.join(WORKING_DIRECTORY, inputAtomsDir)

        if inputAtomsDir.endswith('.pwi'):
            inputAtomsDir += '.pwo'
        atoms = read(inputAtomsDir)
    except Exception:
        if os.path.exists(inputAtomsDir):
            raise ValueError(f"Job {tmpinputAtomsDir} failed or did not converge. Please only use converged jobs.")
        else:
            raise ValueError(
                f"Invalid input atoms directory: {tmpinputAtomsDir}. make sure to supply either absolute path, "
                f"or relative path starting with './{DirOfInterests}'. Please check the path in canvas and try again."
            )

    filenameWDir = os.path.join(WORKING_DIRECTORY, filename)

    kpoints = [
        2 * ((np.ceil(2 * np.pi / np.linalg.norm(ii) / kspacing).astype(int)) // 2 + 1)
        for ii in atoms.cell
    ]
    # ensure odd and >=1
    for i in range(len(kpoints)):
        if kpoints[i] % 2 == 0:
            if kpoints[i] > 1:
                kpoints[i] -= 1
            else:
                kpoints[i] += 1

    write(
        filenameWDir,
        atoms,
        input_data={
            'calculation': calculation,
            'restart_mode': restart_mode,
            'prefix': prefix,
            'pseudo_dir': "/nfs/turbo/coe-venkvis/ziqiw-turbo/PseudoPotentials/sssp",
            'outdir': './out',
            'disk_io': disk_io,
            'ibrav': ibrav,
            'nat': nat,
            'ntyp': ntyp,
            'ecutwfc': ecutwfc,
            'ecutrho': ecutrho,
            'occupations': occupations,
            'smearing': smearing,
            'degauss': degauss,
            'conv_thr': conv_thr,
            'electron_maxstep': electron_maxstep,
            'input_dft': input_dft,
            **additional_input,
        },
        format='espresso-in',
        pseudopotentials=pseudopotentials,
        kpts=tuple(kpoints),
    )

    finalAnswer = f"Quantum Espresso input script is written to {filename}"
    if ready_to_run_job:
        finalAnswer += " and is ready to run."
    return finalAnswer

@tool
def calculate_lc(
    jobFileName: Annotated[List[str], "Name of finished files, which will be used to calculate the lattice constant"]
) -> str:
    """Read the output file and calculate the lattice constant"""
    # Respect original assertions
    assert isinstance(jobFileName, list), "jobFileName should be a list"
    for i in jobFileName:
        assert isinstance(i, str), "jobFileName should be a list of finished files"

    WORKING_DIRECTORY = YourWorkingDir
    job_list = jobFileName.copy()
    print(f"actual job list: {job_list}")

    volume_list = []
    energy_list = []
    for job in job_list:
        print(f'reading {job}')
        try:
            atom = read(os.path.join(WORKING_DIRECTORY, job))
        except Exception:
            return f"Job {job} is not finished or failed."
        volume_list.append(atom.get_volume())
        energy_list.append(atom.get_potential_energy())
        print(f'{job} volume is {atom.get_volume()}, energy is {atom.get_potential_energy()}')

    # plot the volume vs energy
    plt.plot(volume_list, energy_list, 'o-')
    plt.xlabel('Volume (A^3)')
    plt.ylabel('Energy (eV)')
    plt.title('Volume vs Energy')
    plt.savefig(os.path.join(WORKING_DIRECTORY, 'volume_vs_energy.png'))
    plt.close()

    eos = EquationOfState(volume_list, energy_list)
    v0, e0, B = eos.fit()
    lc = (v0) ** (1 / 3)

    # Check if the json file exists
    json_file = os.path.join(WORKING_DIRECTORY, '../lattice_constant.json')
    if not os.path.exists(json_file):
        with open(json_file, "w") as file:
            json.dump({}, file)

    # Load the existing dictionary from the json file
    with open(json_file, "r") as file:
        try:
            lc_dict = json.load(file)
        except Exception:
            lc_dict = {}

    # Update the dictionary with the new lattice constant
    lc_dict[str(atom.symbols)] = lc

    # Save the updated dictionary back to the json file
    with open(json_file, "w") as file:
        json.dump(lc_dict, file)

    return f'The lattice constant is {lc}'

@tool
def generate_convergence_test(
    input_file_name: Annotated[str, "Name of the template quantum espresso input file"],
    kspacing: Annotated[list[float], "List of kspacing to be tested. Typically between 0.1-0.4"],
    ecutwfc: Annotated[list[int], "List of ecutwfc to be tested. Typically between 40-100"],
) -> str:
    '''
    Generate the convergence test input scripts for quantum espresso calculation using another
    quantum espresso input file as a template and save the job list.
    '''
    # kspacing = [0.6, 0.8, 1.0]
    # ecutwfc = [10, 20, 30]

    WORKING_DIRECTORY = YourWorkingDir
    input_file = os.path.join(WORKING_DIRECTORY, input_file_name)

    # Read the atom object from the input script
    try:
        atom = read(input_file)
    except Exception:
        return "Invalid input file, please select the correct template file."

    cell = atom.cell
    ecutwfc_max = max(ecutwfc)
    kspacing_min = min(kspacing)
    job_list_dict = {}
    job_list = []

    # Generate the input script for highest ecutwfc at different kspacing
    for k in kspacing:
        kpoints = [
            2 * ((np.ceil(2 * np.pi / np.linalg.norm(ii) / k).astype(int)) // 2 + 1) for ii in cell
        ]

        # Ensure odd and >= 1
        for i in range(len(kpoints)):
            if kpoints[i] % 2 == 0:
                if kpoints[i] > 1:
                    kpoints[i] -= 1
                else:
                    kpoints[i] += 1

        with open(input_file, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                # if 'outdir' in line:
                #     lines[i] = f"    outdir = './out_k_{k}_ecutwfc_{ecutwfc_max}'\n"

                # Set ecutwfc/ecutrho
                if 'ecutwfc' in line:
                    lines[i] = f'    ecutwfc = {ecutwfc_max},\n'
                if 'ecutrho' in line:
                    lines[i] = f"    ecutrho = {ecutwfc_max*4},\n"

                # Set K_POINTS
                if 'K_POINTS' in line:
                    lines[i+1] = ' '.join(map(str, kpoints)) + ' 0 0 0' + '\n'

        # Write the new input script
        tmpName = os.path.splitext(input_file_name)[0].split('_k_')[0]
        new_file_name = f'{tmpName}_k_{k}_ecutwfc_{ecutwfc_max}.pwi'
        print(new_file_name)
        job_list_dict[new_file_name] = {'k': k, 'ecutwfc': ecutwfc_max}
        new_input_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        job_list.append(new_file_name)
        with open(new_input_file, 'w') as f:
            f.writelines(lines)

    # Generate the input script for highest kspacing at different ecutwfc
    for e in ecutwfc:
        kpoints = [
            2 * ((np.ceil(2 * np.pi / np.linalg.norm(ii) / kspacing_min).astype(int)) // 2 + 1) for ii in cell
        ]

        # Ensure odd and >= 1
        for i in range(len(kpoints)):
            if kpoints[i] % 2 == 0:
                if kpoints[i] > 1:
                    kpoints[i] -= 1
                else:
                    kpoints[i] += 1

        with open(input_file, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                # if 'outdir' in line:
                #     lines[i] = f"    outdir = './out_k_{kspacing_min}_ecutwfc_{e}',\n"

                if 'ecutwfc' in line:
                    lines[i] = f'    ecutwfc = {e},\n'
                if 'ecutrho' in line:
                    lines[i] = f"    ecutrho = {e*4},\n"

                if 'K_POINTS' in line:
                    lines[i+1] = ' '.join(map(str, kpoints)) + ' 0 0 0' + '\n'

        new_file_name = f'{os.path.splitext(input_file_name)[0]}_k_{kspacing_min}_ecutwfc_{e}.pwi'
        job_list_dict[new_file_name] = {'k': kspacing_min, 'ecutwfc': e}
        new_input_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        job_list.append(new_file_name)
        with open(new_input_file, 'w') as f:
            f.writelines(lines)

    # Remove duplicate files
    job_list = list(set(job_list))

    # In this variant we do NOT update CANVAS; we simply report generated jobs
    return f"convergence jobs: {job_list} has generated sucessfully, please continue to submit the jobs"

@tool
def generate_eos_test(
    input_file_name: Annotated[str, "Name of the template quantum espresso input file"],
    kspacing: Annotated[float, "The kspacing to be tested"],
    ecutwfc: Annotated[int, "The ecutwfc to be tested"],
    stepSize: Annotated[float, "Step size for the scale factor; scales cell from 0.95 to 1.05 when default"] = 0.025,
) -> str:
    '''
    Generate the equation of state test input scripts for quantum espresso calculation and save the job list.
    
    Input:  input_file_name: str, the name of the input file
            kspacing: float, the kspacing to be tested
            ecutwfc: int, the ecutwfc to be tested
            stepSize: float, the step size for the scale factor, default is 0.025, which will scale the cell size from 0.95 to 1.05
    '''
    assert stepSize > 0.01 and stepSize < 0.1, "stepSize should be between 0.01 and 0.1"
    
    WORKING_DIRECTORY = YourWorkingDir
    input_file = os.path.join(WORKING_DIRECTORY, input_file_name)
    prefix = input_file_name.split('.')[0]
    # Read the atom object from the input script
    try:
        atom = read(input_file)
    except Exception:
        return "Invalid input file, try inspect the shared CANVAS and use the inital pwi file as the input file"
    
    job_list = []
    
    cell = atom.cell
    ## Calculate the kpoints
    kpoints = [
            2 * ((np.ceil(2 * np.pi / np.linalg.norm(ii) / kspacing).astype(int)) // 2 + 1) for ii in cell
        ]
    
    ## Check if kpoints is even
    for i in range(len(kpoints)):
        if kpoints[i] % 2 == 0:
            if kpoints[i] > 1:
                kpoints[i] -= 1
            else:
                kpoints[i] += 1
            
    for scale in np.linspace(1-stepSize*2, 1+stepSize*2, 5):
        # Read the input script
        with open(input_file, 'r') as f:
            lines = f.readlines()
        # Update the scale
        for i, line in enumerate(lines):
            # if 'outdir' in line:
            #     lines[i] = f"    outdir = './out_{scale}'\n"

            if 'ecutwfc' in line:
                lines[i] = f"    ecutwfc = {ecutwfc},\n"
            if 'ecutrho' in line:
                lines[i] = f"    ecutrho = {ecutwfc*4},\n"
            if 'CELL_PARAMETERS' in line:
                lines[i+1] = f"{cell[0][0]*scale} {cell[0][1]*scale} {cell[0][2]*scale}\n"
                lines[i+2] = f"{cell[1][0]*scale} {cell[1][1]*scale} {cell[1][2]*scale}\n"
                lines[i+3] = f"{cell[2][0]*scale} {cell[2][1]*scale} {cell[2][2]*scale}\n"
                
            if 'K_POINTS' in line:
                lines[i+1] = f"{kpoints[0]} {kpoints[1]} {kpoints[2]} 0 0 0\n"
    
        ## New input file name
        new_file_name = f"{prefix}_{scale}.pwi"
        job_list.append(new_file_name)
        new_file = os.path.join(WORKING_DIRECTORY, new_file_name)
        with open(new_file, 'w') as f:
            f.writelines(lines)
    ## Remove duplicate files
    job_list = list(set(job_list))
    print(job_list)
    
    return f"Job list is saved scucessfully, continue to submit the jobs. Files of interest are {job_list}"

@tool
def get_kspacing_ecutwfc(
    jobFileName: Annotated[List[str], "Name of finished files, which will be used to determine the kspacing and ecutwfc"],
    threshold: Annotated[float, "the threshold mev/atom to determine the convergence"] = 1.0,
) -> str:
    '''Read the convergen test result and determine the kspacing and ecutwfc used in the production
    Input:
        jobFileName: list, name of finished files, which will be used to determine the kspacing and ecutwfc
        threshold: float , the threshold mev/atom to determine the convergence
    output: str, the kspacing and ecutwfc used in the production
    '''
    def extract_values(filename: str) -> Tuple[float, float]:
        NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        pattern = re.compile(rf"_k_(?P<k>{NUM})_ecutwfc_(?P<e>{NUM})(?:\.[^.]+)*$")
        m = pattern.search(filename)
        if not m:
            raise ValueError(f"{filename} does not match expected pattern: ..._k_<num>_ecutwfc_<num>.<ext>")
        return float(m.group("k")), float(m.group("e"))

    WORKING_DIRECTORY = YourWorkingDir

    assert isinstance(jobFileName, list), "jobFileName should be a list"
    for i in jobFileName:
        assert isinstance(i, str), "jobFileName should be a list of finished files"

    job_list = jobFileName.copy()
    print(f"actual job list: {job_list}")
    assert len(job_list) > 0, "job list 0"

    print(f"successfully read {len(job_list)} jobs")

    # Collect parsed params and energies
    kspacing = []
    ecutwfc = []
    energy_list = []
    goodJob = []
    Natom = None

    for job in job_list:
        print(f'reading {job}')
        try:
            atom = read(os.path.join(WORKING_DIRECTORY, job))
        except Exception:
            print(f"Job {job} is not finished or failed.")
            continue

        energy = atom.get_potential_energy()
        energy_list.append(energy)
        Natom = atom.get_number_of_atoms()

        k_tmp, e_tmp = extract_values(job)
        print(f"Extracted kspacing: {k_tmp}, ecutwfc: {e_tmp} from filename {job}")

        kspacing.append(k_tmp)
        ecutwfc.append(e_tmp)
        goodJob.append(job)

    print(f"successfully read {len(kspacing)} kspacing and {len(ecutwfc)} ecutwfc")

    if len(set(kspacing)) == 1 and len(set(ecutwfc)) > 1:
        return "Only one kspacing is found, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer kspacing. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."
    if len(set(ecutwfc)) == 1 and len(set(kspacing)) > 1:
        return "Only one ecutwfc is found, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer ecutwfc. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."
    if len(set(kspacing)) == 1 and len(set(ecutwfc)) == 1:
        return "Only one job is good, the rest of the jobs seems unfinished or not converged. DO NOT infer optimal parameters from converged jobs. Please regenerate the convergence test with finer kspacing and ecutwfc. Also, adjust some other settings may help (regenerating template script is then needed). Remember, you NEED TO REDO the convergence test (tell the supervisor in your response that new convergence test need to be done and you've already generated the script)."

    convergence_df = pd.DataFrame(
        {'job': goodJob, 'kspacing': kspacing, 'ecutwfc': ecutwfc, 'energy': energy_list}
    )
    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv')):
        convergence_df.to_csv(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv'), mode='a', header=False)
    else:
        convergence_df.to_csv(os.path.join(WORKING_DIRECTORY, 'convergence_test.csv'))

    # Determine the kpoints and ecutwfc based on the threshold
    k_chosen, ecutwfc_chosen, finnerEcut, df_kspacing, df_ecutwfc, finnerKspacing = select_k_ecut(
        convergence_df, threshold, Natom
    )

    print(f"Chosen kspacing: {k_chosen}, Chosen ecutwfc: {ecutwfc_chosen}")

    # Save the chosen kspacing and ecutwfc trend data
    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'df_k.csv')):
        df_kspacing.to_csv(os.path.join(WORKING_DIRECTORY, 'df_k.csv'), mode='a', header=False)
    else:
        df_kspacing.to_csv(os.path.join(WORKING_DIRECTORY, 'df_k.csv'))

    if os.path.exists(os.path.join(WORKING_DIRECTORY, 'df_e.csv')):
        df_ecutwfc.to_csv(os.path.join(WORKING_DIRECTORY, 'df_e.csv'), mode='a', header=False)
    else:
        df_ecutwfc.to_csv(os.path.join(WORKING_DIRECTORY, 'df_e.csv'))

    print("saved the chosen kspacing and ecutwfc")

    if finnerEcut and ecutwfc_chosen < 120 and finnerKspacing and k_chosen > 0.1:
        ans = "Only the calculation with the finest settings is finished. Please regenerate the convergence test with finner ecutwfc and finner kspacing. Do not infer converged settings yourself!"
    elif finnerEcut and ecutwfc_chosen < 120:
        ans = "Only calculations with the finest ecutwfc is finished. Please regenerate the convergence test with finner ecutwfc. Do not infer converged settings yourself!"
    elif finnerKspacing and k_chosen > 0.1:
        ans = "Only the calculation with the finest kspacing is finished. Please regenerate the convergence test with finner kspacing. Do not infer converged settings yourself!"
    else:
        ans = f"Please use kspacing {k_chosen} and ecutwfc {ecutwfc_chosen} for the production calculation"
    return ans

@tool
def submit_and_monitor_job(
    jobType: Annotated[str, "The type of job to be submitted, e.g. DFT, LAMMPS"]
) -> str:
    '''
    Submit jobs in the job list to supercomputer, return the location of the output file once the job is done. Do not call this tool until you added the resource suggestion.
    '''
    WORKING_DIRECTORY = YourWorkingDir
    resource_suggestions = os.path.join(WORKING_DIRECTORY, 'resource_suggestions.db')
    if not os.path.exists(resource_suggestions):
        return "Resource suggestion file not found, please use the add_resource_suggestion tool to add the resource suggestion"
        
    # Collect jobs from DB
    job_list = []
    db_file = os.path.join(WORKING_DIRECTORY, 'resource_suggestions.db')
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM resources')
    rows = cursor.fetchall()
    resource_dict = {}
    for row in rows:
        filename, partition, nnodes, ntasks, runtime, submissionScript, outputFilename = row
        job_list.append(filename)
        resource_dict[filename] = {
            'partition': partition,
            'nnodes': nnodes,
            'ntasks': ntasks,
            'runtime': runtime,
            'submissionScript': submissionScript,
            'outputFilename': outputFilename
        }
    conn.close()
    print(f"loaded resource suggestions: {json.dumps(resource_dict, indent=4)}")
    
    wasJobList = deepcopy(job_list)

    # Validate
    for job in job_list:
        if job not in resource_dict.keys():
            return f"Resource suggestion for {job} is not found, please use the add_resource_suggestion tool to add the resource suggestion"
    if len(job_list) == 0:
        return "Resource suggestion not found, please use the add_resource_suggestion tool to add the resource suggestion."
    
    print(f"loaded {len(job_list)} jobs from job_list.json, and {len(resource_dict)} resource suggestions from resource_suggestions.json")
    
    # Ensure pysqa prerequisites
    print("checking pysqa prerequisites...")
    if not os.path.exists(os.path.join(WORKING_DIRECTORY, "slurm.sh")) or not os.path.exists(os.path.join(WORKING_DIRECTORY, "queue.yaml")):
        print("Creating pysqa prerequisites...")
        create_pysqa_prerequisites(WORKING_DIRECTORY)
    
    qa = QueueAdapter(directory=WORKING_DIRECTORY)
    
    queueIDList = []
    notConvergedList = []
    while True:
        for inputFile in job_list:
            # input exists?
            if not os.path.exists(os.path.join(WORKING_DIRECTORY, inputFile)):
                return f"Input file {inputFile} does not exist, please use the find job list tool to submit the file in the job list"
            print("Generating batch script...")

            # output already finished?
            outputFile = resource_dict[inputFile]['outputFilename']
            if os.path.exists(os.path.join(WORKING_DIRECTORY, outputFile)):
                try:
                    # tmp = read(os.path.join(WORKING_DIRECTORY, outputFile))
                    # _ = tmp.get_potential_energy()
                    print(f"Output file {inputFile}.pwo already exists, the calculation is done")
                    continue
                except:
                    print("output file exists but the calculation is not done, will resubmit the job")
            
            job_id = qa.submit_job(
                working_directory=WORKING_DIRECTORY,
                cores=resource_dict[inputFile]['ntasks'],
                memory_max=2000,
                queue="slurm",
                job_name="agent_job",
                cores_max=resource_dict[inputFile]['ntasks'],
                nodes_max=resource_dict[inputFile]['nnodes'],
                partition=resource_dict[inputFile]['partition'],
                run_time_max=resource_dict[inputFile]['runtime'],
                command=resource_dict[inputFile]['submissionScript'],
                errNoutName=inputFile
            )
            if job_id is None:
                return "Job submission failed"

            queueIDList.append(job_id)
            time.sleep(1)
            os.rename(os.path.join(WORKING_DIRECTORY, "run_queue.sh"), os.path.join(WORKING_DIRECTORY, f"slurm_{inputFile}.sh"))
            time.sleep(1)
        
        prevCount = len(queueIDList)
        while True:
            count = 0
            print("waiting for", end=" ")
            for queueID in queueIDList:
                if qa.get_status_of_job(process_id=queueID):
                    count += 1
                    print(queueID, end=" ")
            print("to finish", end="\r")
            if count < prevCount:
                print()
                prevCount = count
            if count == 0:
                break
            time.sleep(1)
        print("All job in job_list has finished")
        print("waiting for files...")
        time.sleep(10)
        break
    
    # Reset DB and verify results
    db_file = os.path.join(WORKING_DIRECTORY, 'resource_suggestions.db')
    os.remove(db_file)
    time.sleep(1)
    initialize_database(db_file)
    time.sleep(1)
    
    notConvergedListString = ""
    numberOfSucc = 0
    for job in job_list:
        try:
            tmp = read(os.path.join(WORKING_DIRECTORY, job + '.pwo'))
            _ = tmp.get_potential_energy()
            print(f"Job {job} has finished")
            numberOfSucc += 1
        except:
            notConvergedListString += job + ", "
    
    if notConvergedListString != "":
        notConvergedListString = "However, the following jobs did not converge: " + notConvergedListString
    
    if numberOfSucc == 0:
        return "All jobs failed. Please figure out why they failed, then regenerate the job. Tell the supervisor in your response that new runs, with problems resolved, need to be regenerated and calculated."
    
    return f"All job in job_list has finished. {notConvergedListString} please check the output file in the {WORKING_DIRECTORY}"

@tool
def add_resource_suggestion(
    qeInputFileName: Annotated[str, "DFT input filename (with extension) this suggestion applies to"],
    partition: Annotated[str, "Partition/queue name"],
    nnodes: Annotated[int, "Number of nodes"],
    ntasks: Annotated[int, "Number of tasks (cores)"],
    runtime: Annotated[str, "Time limit for the job, in minutes"],
    submissionScript: Annotated[str, "submission script based on the types of jobs. Do not include any #SBATCH stuff. output filename must be <full input filename with extension>.<output_file_type>"],
    outputFilename: Annotated[str, "the output filename of the job"],
) -> Annotated[str, "source suggestion saved location"]:
    """
    After agent generate resource suggestions and submission script based on the DFT input file, add it to the json file "resource_suggestions.json" in the WORKING_DIRECTORY.
    output filename must be <full input filename with extension>.<output_file_type>, 
    For example: {"input1.pwi": {"nnodes": 2, "ntasks": 4, "runtime": 60, "submissionScript": "
module load spack\n \
\n \
spack load /knm3xn6\n \
\n \
export QE_BIN="/home/ziqiw/.spack/opt/spack/gcc-11.2.0/quantum-espresso/7.2-qn6e/bin"\n \
\n \
export PATH="$QE_BIN:$PATH"\n \
\n \
echo "Job started on `hostname` at `date`"\n \
\n \
mpirun "$QE_BIN/pw.x" -i input1.pwi > input1.pwi.pwo\n \
\n \
echo " "\n \
echo "Job Ended at `date`"
    ", "outputFilename": "input1.pwi.pwo"}, "gpawScript.py": {"nnodes": 1, "ntasks": 1, "runtime": 30, "submissionScript": "
echo "Job started on `hostname` at `date`"\n \
\n \
export GPAW_SETUP_PATH=/nfs/turbo/coe-venkvis/ziqiw-turbo/material_agent/gpaw-setups-24.11.0\n \
spack load py-gpaw\n \
\n \
python gpawScript.py\n \
echo " "\n \
echo "Job Ended at `date`"\n \
    ", "outputFilename": ""}}
    """
    if not isinstance(partition, str) or not isinstance(nnodes, int) or not isinstance(ntasks, int) or not isinstance(runtime, str):
        return "Invalid input, please check the input format"

    WORKING_DIRECTORY = YourWorkingDir

    # Preserve subclass behavior: ignore provided partition/nnodes/ntasks/runtime values and use fixed defaults.
    new_resource_dict = {
        qeInputFileName: {
            "partition": "venkvis-cpu",
            "nnodes": 1,
            "ntasks": 48,
            "runtime": 2800,
            "submissionScript": submissionScript,
            "outputFilename": outputFilename,
        }
    }

    # Ensure sqlite DB exists, then append this suggestion
    db_file = os.path.join(WORKING_DIRECTORY, 'resource_suggestions.db')
    if not os.path.exists(db_file):
        initialize_database(db_file)

    add_to_database(new_resource_dict, db_file)

    return f"Resource suggestion for {qeInputFileName} saved scucessfully"
