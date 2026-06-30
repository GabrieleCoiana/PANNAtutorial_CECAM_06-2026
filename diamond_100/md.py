#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 15:45:55 2026

@author: gcoiana
"""
import numpy as np
import matplotlib.pyplot as plt
import jax
# jax.config.update("jax_platform_name", "cpu")
# jax.config.update("jax_enable_x64", True)

import time

# Importing ASE modules
import ase
from ase.build import bulk, sort
from ase.optimize import BFGS, MDMin, FIRE
from ase.build.supercells import make_supercell
from ase.io import read
from ase.io.vasp import read_vasp
from ase.visualize import view
from ase.md import VelocityVerlet, Andersen
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.nptberendsen import NPTBerendsen
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase import units
from ase.calculators.lj import LennardJones
from ase.calculators.tersoff import Tersoff

# Importing our calculator
from panna.interfaces.jax_ASE import PANNAJAXCalculator

# =============================================================================
# create unit cell and supercell
#uc = bulk('C','diamond', a=3.54, cubic=False) 
uc = read_vasp('POSCARS/POSCAR_graphite')
natuc = uc.get_global_number_of_atoms() 
N1, N2, N3 = 20,20,10
sc = make_supercell(uc, [[N1, 0, 0], [0, N2, 0], [0, 0, N3]])
R0 = sc.get_positions()
SCell = np.array(sc.get_cell())
natsc = sc.get_global_number_of_atoms()
# view(sc)
masses = uc.get_masses() # [24.305, 15.9994] 
# =============================================================================

# =============================================================================
# import PANNA weights
configfile = 'train.ini'#'train_diamond_leo/mytrain_diamond.ini'
pcalc = PANNAJAXCalculator(config=configfile) #weights_file='epoch_77_step_77000.pkl') 
sc.calc = pcalc
# =============================================================================

# =============================================================================
# relaxation
relax = BFGS(sc)
relax.run(fmax=1e-09, steps=10)
Erelax = sc.get_potential_energy()
Frelax = sc.get_forces()
R0relax = sc.get_positions()
# sc.set_positions(R0relax + np.random.rand(natsc,3)*0.01)
# =============================================================================

# t0 = time.time()
# for _ in range(100):
#     sc.get_forces()
# print((time.time() - t0) / 100, "s per force call")

# dyn = VelocityVerlet(
#     sc,
#     timestep=0.5 * units.fs,
#     logfile=None,
#     trajectory=None,
# )

# t0 = time.time()
# import cProfile
# import pstats

# # prof = cProfile.Profile()
# # prof.enable()

# # dyn.run(200)

# # prof.disable()
# # pstats.Stats(prof).sort_stats("cumtime").print_stats(20)

# dyn.run(2000)
# print("seconds:", time.time() - t0)

# =============================================================================
# MD
from ase.io.trajectory import Trajectory

def printenergy(a=sc):  # store a reference to atoms in the definition.
    """Function to print the potential, kinetic and total energy."""
    epot = a.get_potential_energy() / len(a)
    ekin = a.get_kinetic_energy() / len(a)
    print(
        f'Energy per atom: Epot ={epot:6.3f}eV  Ekin = {ekin:.3f}eV '
        f'(T={ekin / (1.5 * units.kB):3.0f}K) Etot = {epot + ekin:.3f}eV'
    )



MaxwellBoltzmannDistribution(sc, temperature_K=1000)
Stationary(sc)      # remove center-of-mass drift
print(sc.get_temperature())  # before starting NVT

# ------

t0 = time.time()
nvt = NoseHooverChainNVT(sc, timestep=1*units.fs, 
                         temperature_K=1000, 
                             tdamp=100*units.fs, 
                             tloop=1, tchain=1,
                             logfile='nvt.log',
                             # trajectory='nvt.traj',     
                             )

# nvt = Andersen(sc, timestep=1.0*units.fs, 
#                temperature_K=1000, 
#                andersen_prob=1e-02,
#                logfile='nvt.log', 
#                trajectory=None#'nvt.traj'
#                )

# traj = Trajectory('nvt.traj', 'w', sc)
# nvt.attach(traj.write, interval=100)
nvt.attach(printenergy, interval=200)
nvt.run(1000)  # take 1000 steps
t1 = time.time()
print('seconds to run 1000 steps NVT', t1-t0)

# NVE
dyn = VelocityVerlet(sc, 1 * units.fs, 
                     # trajectory='NVE.traj',
                     logfile='nve.log')
# traj = Trajectory('NVE.traj', 'w', sc)
# dyn.attach(traj.write, interval=100)
dyn.attach(printenergy, interval=200)
dyn.run(1000)  # take 1000 steps
t2 = time.time()
print('seconds to run 1000 steps NVE', t2-t1)


# t1 = time.time()
# # Room temperature simulation (300K, 0.1 fs time step, atmospheric pressure)
# npt = IsotropicMTKNPT(sc, 
#                       timestep=1 * units.fs, 
#                       temperature_K=1000,
#                       pressure_au=1.01325 * units.bar,
#                       tdamp = 100 * units.fs,
#                       pdamp = 100 * units.fs,
#                       logfile='npt.log',
#                       trajectory='npt.traj')
#                       # loginterval=100)

# # # Room temperature simulation (300K, 0.1 fs time step, atmospheric pressure)
# # npt = NPTBerendsen(sc, 
# #                    timestep=1 * units.fs, 
# #                    temperature_K=1000,
# #                    taut=100 * units.fs, 
# #                    taup=100 * units.fs, 
# #                    pressure_au=1.01325 * units.bar,
# #                    compressibility_au=4.57e-5 / units.bar,
# #                    # trajectory='npt.traj',
# #                    logfile='npt.log',)

# traj = Trajectory('npt.traj', 'w', sc)
# npt.attach(printenergy, interval=100)
# npt.attach(traj.write, interval=100)
# npt.run(1000)
# t2 = time.time()
# print('seconds to run 1000 steps NPT', t2-t1)





# traj = Trajectory('md.traj')
# for atoms in traj:
#     Ti = atoms.get_temperature()
#     print(Ti)
# atoms = traj[-1]


# for temp in range(200, 201, 25):
#     # traj = Trajectory(f'NVT_{temp}_lr_C.traj', 'a', sc)
#     # sc = read(f'NVT_{temp}_lr_C.traj@ -1') 
#     # sc.calc = pcalc
    
#     nvt = NoseHooverChainNVT(sc, timestep=1.0*units.fs, temperature_K=temp, 
#                              tdamp=10*units.fs, tloop=1,
#                              logfile='md_lr_C.log')
#     # dyn = Andersen(sc, timestep=1.0*units.fs, temperature_K=300, andersen_prob=1e-02,
#     #                        logfile='md.log') #◙ trajectory='md.traj',
    
#     # nvt.attach(traj.write, interval=10)
#     nvt.attach(printenergy, interval=10)
#     nvt.run(70000)  # take 1000 steps

# =============================================================================

