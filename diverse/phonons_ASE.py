#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 30 11:41:27 2026

@author: gcoiana
"""
import jax
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

# Importing ASE modules
import ase
from ase.build import bulk, sort
from ase.optimize import BFGS
from ase.build.supercells import make_supercell
from ase.visualize import view
from ase.io.vasp import read_vasp
from ase.filters import FrechetCellFilter, StrainFilter
from ase.dft.kpoints import BandPath

from ase.phonons import Phonons
from ase.build import bulk
from ase.calculators.emt import EMT
import numpy as np


# Importing our calculator
from panna.interfaces.jax_ASE import PANNAJAXCalculator_new
from phonon_utils import get_phonons, get_phonons_increasing_scells #R_matrix, get_D, get_D_multiplicity, get_eigvals_eigvec, get_force_constants, get_commensurate_kpath, get_kpath_many



# =============================================================================
# create unit cell and supercell
#uc = bulk('C','diamond', a=3.588, cubic=False) 
uc = read_vasp('POSCARS/POSCAR_graphite')
natuc = uc.get_global_number_of_atoms() 
N1, N2, N3 = 1,1,1
sc = make_supercell(uc, [[N1, 0, 0], [0, N2, 0], [0, 0, N3]])
R0 = sc.get_positions()
SCell = np.array(sc.get_cell())
natsc = sc.get_global_number_of_atoms()
# sc = sort(sc)
# view(sc)
masses = uc.get_masses() # [24.305, 15.9994] 
# =============================================================================

# =============================================================================
# import PANNA weights
configfile = 'train_diverse/mytrain_diverse.ini'
pcalc = PANNAJAXCalculator_new(config=configfile, )
                           # weights_file='epoch_217_step_217000.pkl') 
sc.calc = pcalc
# =============================================================================

# # =============================================================================
# # relaxation
# # sf = StrainFilter(sc) # or StrainFilter
# # relax = BFGS(sf)
# relax = BFGS(sc)
# relax.run(fmax=1e-09, steps=20)
# Erelax = sc.get_potential_energy() #* 1/Ha_to_ev
# Frelax = sc.get_forces() #/ CONV_FACT_f 
# SCellrelax = sc.get_cell()
# stressrelax = sc.get_stress()
# # R = sc.get_positions()

# # print(np.linalg.norm(R-R0, axis=1).max())
# print('Max force component', abs(Frelax).max(), 'ev/A')
# print('relaxed stresses ', stressrelax)
# alat_relax = (4*SCellrelax.volume)**(1/3)
# alpha, beta, gamma = SCellrelax.angles()
# print('alat [A]', alat_relax)
# print('alpha, beta, gamma [deg]', alpha, beta, gamma)

# view(sc)
# # =============================================================================

# =============================================================================
# ASE phonons

# 1. finite-displacement force calculations
ph = Phonons(sc, sc.calc, supercell=(4,4,4), delta=0.01)
ph.run()

# 2. read force constants
ph.read(acoustic=False)

# # 3. define path: Γ-X-W-K-Γ-L
# kinput_scaled = np.array([
#     [0.000, 0.000, 0.000],   # Γ
#     [1/3, 1/3, 0.000],   # K
#     # [0.000, 0.500, 0.000],   # M
#     # [0.000, 0.000, 0.000],   # Γ
#     # [0.000, 0.000, 0.500]    # A
# ])


path = sc.cell.bandpath(
    path='GKMGA',
    npoints=100
)


# 4. phonon band structure
bs = ph.get_band_structure(path)

# 5. plot
bs.plot()
Dlist = ph.D_N
ph.clean()



# # path = BandPath(
# #     cell=sc.cell,
# #     kpts=kinput_scaled,
# #     special_points={
# #         'G': [0.000, 0.000, 0.000],
# #         # 'X': [0.000, 0.500, 0.500],
# #         # 'W': [0.250, 0.750, 0.500],
# #         'K': [0.333, 0.333, 0.000],
# #         # 'L': [0.500, 0.500, 0.500],
# #     },
# #     path='GK',
# # )

h = SCell
kps_sc = path.kpts
Hk = np.array(sc.cell.reciprocal()).T * 2*np.pi #*4
# Hk2 = np.linalg.inv(SCell) * 2*np.pi
aa = 1/2/np.pi * Hk @ h
kps = kps_sc @ Hk 


# =============================================================================
