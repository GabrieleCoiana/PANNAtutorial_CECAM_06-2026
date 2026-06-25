#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 24 18:44:14 2026

@author: gcoiana
"""
import numpy as np
# import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
# jax.config.update("jax_disable_jit", True)
# jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_debug_nans", True)
# jax.config.update("jax_platform_name", "cpu")

import haiku as hk
from panna.jax.model_jax import make_model

# =============================================================================
# train
from panna import train_jax
parameters, pre, batch, model_state = train_jax.main(argstr='-ctrain.ini', shell=False)
# =============================================================================


# # with open('MgO/fq_pol_mod/train_MgO_fq_dEq_asap_gc_Zref2_alpha20/models/epoch_100_step_10000.pkl', 'rb') as f:
# #     model_state = pickle.load(f)
# # # Creating model
# raw_model = make_model(parameters, pre=pre)
# model = hk.without_apply_rng(hk.transform(raw_model))
# rngkey = jax.random.PRNGKey(42)
# model_state = model.init(rngkey, batch)
# applymodel = jax.jit(model.apply)
# # # preds = applymodel(model_state, batch)
# e,f = applymodel(model_state, batch)
# e,f = np.array(e), np.array(f)
# # # A, b, e, e_plus_kappas, linsys_masks = applymodel(model_state, batch)
# # # A, b, e, e_plus_kappas, linsys_masks = np.array(A), np.array(b), np.array(e), np.array(e_plus_kappas), np.array(linsys_masks)



