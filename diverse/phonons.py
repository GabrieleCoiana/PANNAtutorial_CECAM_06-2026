#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 10:44:38 2026

@author: gcoiana
"""
import numpy as np
import matplotlib.pyplot as plt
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


# Importing our calculator
from panna.interfaces.jax_ASE import PANNAJAXCalculator_new
from phonon_utils import get_phonons, get_phonons_increasing_scells #R_matrix, get_D, get_D_multiplicity, get_eigvals_eigvec, get_force_constants, get_commensurate_kpath, get_kpath_many

CONV_FACT_f = 51.44
Ang_to_bohr = 1.88973
CONV_FACT = 14.39964547842567
Ha_to_ev = 27.2114

# =============================================================================
# create unit cell and supercell
#uc = bulk('C','diamond', a=3.588, cubic=False) 
uc = read_vasp('POSCARS/POSCAR_graphite')
natuc = uc.get_global_number_of_atoms() 
N1, N2, N3 = 4,4,2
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


# =============================================================================
# relaxation
# sf = StrainFilter(sc) # or StrainFilter
# relax = BFGS(sf)
relax = BFGS(sc)
relax.run(fmax=1e-09, steps=20)
Erelax = sc.get_potential_energy() #* 1/Ha_to_ev
Frelax = sc.get_forces() #/ CONV_FACT_f 
SCellrelax = sc.get_cell()
stressrelax = sc.get_stress()
# R = sc.get_positions()

# print(np.linalg.norm(R-R0, axis=1).max())
print('Max force component', abs(Frelax).max(), 'ev/A')
print('relaxed stresses ', stressrelax)
alat_relax = (4*SCellrelax.volume)**(1/3)
alpha, beta, gamma = SCellrelax.angles()
print('alat [A]', alat_relax)
print('alpha, beta, gamma [deg]', alpha, beta, gamma)

# view(sc)
# =============================================================================

# =============================================================================
# Phonons
# kinput_scaled = np.array([[0,0,0],[.5,0,.5],[.5,.5,1],[0,0,0],[.5,.5,.5]])
# kinput_scaled = np.array([[0,0,0],[.5,0,.0],[.5,.5,0],[0,0,0],[.5,.5,.5]])
kinput_scaled = np.array([
    [0.000, 0.000, 0.000],   # Γ
    [1/3, 1/3, 0.000],   # K
    [0.000, 0.500, 0.000],   # M
    [0.000, 0.000, 0.000],   # Γ
    [0.000, 0.000, 0.500]    # A
])


labels = ['G','K','M','G','A']
interp = 20
tol = 1e-03
asr = True
dx_and_sx = True
save_freqs_eigvecs = False
connect_bands = False
verbose = True
appendix = ''
inputs_phonons = (natuc, N1, N2, N3, kinput_scaled, labels, interp, masses)
x, xcom, xlabels, kps_sc, kps, frequencies_list, eigvecs_list, Ds_list, K = get_phonons(sc, inputs_phonons, asr=asr, dx_and_sx=dx_and_sx, save_freqs_eigvecs=save_freqs_eigvecs, appendix=appendix, tol=tol, connect_bands=connect_bands, verbose=verbose)
# scells, frelax = [3,4,5], False
# x, frequencies_list, eigvecs_list, xcom, xlabels = get_phonons_increasing_scells(uc, pcalc, scells, kinput_scaled, labels, frelax, asr=asr, dx_and_sx=dx_and_sx, save_freqs_eigvecs=save_freqs_eigvecs, appendix=appendix, tol=tol, connect_bands=connect_bands)
# =============================================================================


# =============================================================================
# band plotting
fig,ax = plt.subplots()
for i in range(natuc*3):
   nn, = ax.plot(x, frequencies_list[i], c='r', label='')#, marker='o', )
   # nn = ax.scatter(x, frequencies_list[i], c='r', label='')#, marker='o', )

# ax.legend(handles=[nn,  pff[0]])
# ax.set_xticks(xcom), ax.set_xticklabels(xlabels)
# ax.set_ylabel('THz'), ax.set_title('Phonons in ...')
# plt.savefig('aaa.pdf')#, dpi=300)
# =============================================================================





