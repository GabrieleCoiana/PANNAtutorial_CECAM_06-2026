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
from panna.interfaces.jax_ASE import PANNAJAXCalculator
from phonon_utils import get_phonons, get_phonons_increasing_scells #R_matrix, get_D, get_D_multiplicity, get_eigvals_eigvec, get_force_constants, get_commensurate_kpath, get_kpath_many

CONV_FACT_f = 51.44
Ang_to_bohr = 1.88973
CONV_FACT = 14.39964547842567
Ha_to_ev = 27.2114
evA3_to_GPa = 160.21766208


# =============================================================================
# create unit cell and supercell
uc = bulk('C','diamond', a=3.555, cubic=False) 
# uc = read_vasp('POSCARS/POSCAR_graphite')
natuc = uc.get_global_number_of_atoms() 
N1, N2, N3 = 1,1,1
sc = make_supercell(uc, [[N1, 0, 0], [0, N2, 0], [0, 0, N3]])
R0 = sc.get_positions()
SCell = np.array(sc.get_cell())
V0 = np.linalg.det(SCell)
natsc = sc.get_global_number_of_atoms()
# view(sc)
masses = uc.get_masses() # [24.305, 15.9994] 
# =============================================================================

# =============================================================================
# import PANNA weights
configfile = 'train.ini'#'train_diamond_leo/train.ini' #
pcalc = PANNAJAXCalculator(config=configfile,
                           weights_file=-1)#'epoch_930_step_93000.pkl') 
sc.calc = pcalc
# =============================================================================


# =============================================================================
# relaxation
sf = StrainFilter(sc) # or StrainFilter
relax = BFGS(sf)
relax.run(fmax=1e-07, steps=20)
Erelax = sc.get_potential_energy() #* 1/Ha_to_ev
Frelax = sc.get_forces() #/ CONV_FACT_f 
stressrelax = sc.get_stress()
SCellrelax = uc.get_cell()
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
# from stresses 
SCell0 = sc.get_cell().array.copy()
V0 = sc.get_volume()

eps = 1e-4   # try 1e-3 to 5e-3

def pressure_at_scale(scale):
    sc.set_cell(scale * SCell0, scale_atoms=True)
    stress = sc.get_stress(voigt=False)
    return -np.trace(stress) / 3   # ASE pressure convention

P_plus = pressure_at_scale(1 + eps)
V_plus = sc.get_volume()

P_minus = pressure_at_scale(1 - eps)
V_minus = sc.get_volume()

B = -V0 * (P_plus - P_minus) / (V_plus - V_minus) * evA3_to_GPa

sc.set_cell(SCell0, scale_atoms=True)

print('# =======================================')
print('Bulk modulus from stress [GPa] ', B)

sc.set_cell(SCell0, scale_atoms=True)
# =============================================================================


# =============================================================================
# EoS
# two typical EOS functions
def murnagham(V, V0, E0, K0, K1):
    return E0 + K0*V0 * ( 1/(K1*(K1-1))*(V/V0)**(1-K1) + V/(V0*K1) - 1/(K1-1) )

def birch_murnagham(V, V0, E0, K0, K1):
    return E0 + 9/16*V0*K0 * ( ((V0/V)**(2/3) -1)**3 * K1 + ((V0/V)**(2/3) -1)**2 * (6-4*(V0/V)**(2/3)) )


# Calculating E(V)
du = 0.001
dus = np.arange(-0.01, 0.01001, du)

energies, vols, alats = [], [], []
for i,du in enumerate(dus):
    eps = np.array([[du,0,0],[0,du,0],[0,0,du]])
    SCelld = (np.eye(3) + eps) @ SCell0
    vold = np.linalg.det(SCelld)
    alats.append((4*vold)**(1/3) )
    sc.set_cell(SCelld, scale_atoms=True)
    
    # relaxation
    #relax = BFGS(sc)
    #relax.run(fmax=1e-09, steps=20)
    energyd = float(sc.get_potential_energy())
    
    energies.append(energyd)
    vols.append(vold)
energies, vols = np.array(energies), np.array(vols)
# =============================================================================

fig,ax = plt.subplots()
ax.plot(alats, energies)


# =============================================================================
# Fitting
from scipy.optimize import curve_fit

evA3_to_GPa = 160.21766
init_B0 = 300

# # fitting to polynomial
# max_deg = 5
# z = np.polyfit(vol, energy, max_deg)
# p = np.poly1d(z)
# vs = np.arange(vol.min(), vol.max(), 0.001)
# es = p(vs)
# index_min = np.argwhere(p(vs) == p(vs).min())
# V0 = vs[index_min] 
# B = V0 * p[2] * evA3_to_GPa
# print(B)


#fitting to Murnagham
popt1, pcov1, info, mesg, ier = curve_fit(murnagham, vols, energies, p0=[vols.mean(), energies.min(), init_B0, 100], full_output=True)
# res = least_squares(murnagham, vol, args=[vol.mean(), energy.min(), 400,100])#, energy)#, p0=[], full_output=True)
perr1 = np.sqrt(np.diag(pcov1))
lsq1 = np.sqrt( np.mean( (murnagham(vols, *popt1) - energies)**2))
V1 = popt1[0]
B1 = popt1[2] * evA3_to_GPa


#fitting to Birch-Murnagham
popt2, pcov2 = curve_fit(birch_murnagham, vols, energies, p0=[vols.mean(), energies.min(), init_B0 ,100], full_output=False)
perr2 = np.sqrt(np.diag(pcov2))
lsq2 = np.sqrt( np.mean( (birch_murnagham(vols, *popt2) - energies)**2))
V2 = popt2[0]
B2 = popt2[2] * evA3_to_GPa

print('# =======================================')
print('Fitting to Murnagham eos:')
print('Bulk modulus [GPa]', B1)
print('Equilibrium volume [A^3] ', V1)
print('Equilibrium lattice param [A]', (4*V1)**(1/3))
print('RMSE: ', lsq1)
print("Error in the parameters V0, E0, K0, K1 ", perr1)
print((V1*8)**(1/3))

print('# =======================================')
print('Fitting to Birch-Murnagham eos')
print('Bulk modulus [GPa]', B2)
print('Equilibrium volume [A^3] ', V2)
print('Equilibrium lattice param [A]', (4*V2)**(1/3))
print('RMSE: ', lsq2)
print("Error in the parameters V0, E0, K0, K1 ", perr2)
print((V2*8)**(1/3))
print('# =======================================')


# save eos to file
vvols = np.linspace(vols.min(), vols.max(), 100)
nvols = len(vvols)
B = np.zeros((nvols,4))
B[:,0], B[:,1], B[:,2], B[:,3]  = range(nvols), vvols, murnagham(vvols, *popt1), birch_murnagham(vvols, *popt2) 
with open('vol_vs_energy.txt', 'ab') as f:
    f.write(b'\n\n')
    np.savetxt(f, B)

# # saving to file for ev.x of qe
# C = np.zeros_like(A)
# C[:,0], C[:,1] = vol, energy*ev_to_Ry
# np.savetxt('vvse', C)


fig,ax = plt.subplots()
ax.scatter(vols, energies, label='calculated')
# ax.plot(vs, p(vs))
vs = np.arange(vols.min(), vols.max(), 0.001)
ax.plot(vs, murnagham(vs, *popt1), label='Murnagham B='+str(np.round(B1,2)))
ax.plot(vs, birch_murnagham(vs, *popt2), label='Birch-Murnagham B='+str(np.round(B2,2)))

ax.set_xlabel('volume [A$^3$]')
ax.set_ylabel('energy [ev]')
ax.legend()
ax.set_title('Bulk modulus')
# fig.savefig('Bulk_modulus.png')
# =============================================================================


