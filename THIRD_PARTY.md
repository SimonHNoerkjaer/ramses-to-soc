# Third-party attribution

The bundled converter is derived from Mika Juvela's OT_library.py and ISM
OpenCL kernels (https://github.com/mjuvela/ISM). GPL version 3 is included
in LICENSE. This distribution uses GPL-3.0 for the combined code.

The exact local sources used were archived under MSc/; these paths are
provenance only and are never runtime dependencies.

- `MSc/software/SOC/OT_library.py`
  SHA256: `40a20d59ef1f0f095f59d77fa7e614f31ec4198a51936076cb80f5b29d3ec39f`
- `MSc/workspaces/soc_workspace/stuff_from_mika/ISM/LICENSE`
  SHA256: `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`
- `MSc/workspaces/soc_workspace/stuff_from_mika/ISM/starformation/Python/MJ/MJ/Aux/kernel_points_to_octree.c`
  SHA256: `3d5c113a5e91de7ea9ab09df0aeb434883744db6ecad2ba89fbe025b6220bcaf`
- `MSc/workspaces/soc_workspace/stuff_from_mika/ISM/starformation/Python/MJ/MJ/Aux/kernel_I2F_F2I.c`
  SHA256: `0e3a9339057fccf2ef7085b3c7e8c68ec8a19bf33404b7f5e926710a12d1eccb`

Included Python functions: I2F, F2I, OT_ReadHierarchyV, OT_WriteHierarchyV,
I2F_CL, OT_points_to_octree, and the SOC portion of YT2SOC_RAMSES.
Kernels are copied byte for byte. Python adaptations: repository-relative
kernel paths; explicit OpenCL device selection; empty I2F input handling;
int32 allocation guard; reject unsupported LOC/subvolume/level-limit options;
check cubic root dimensions; return unit/domain metadata. No changes to the
legacy full-domain coordinate ordering, density scaling or link encoding.
Defs.py is unnecessary for this subset and is not imported.

The legacy converter's LMAX argument was overwritten internally. The new
CLI deliberately exposes no refinement limit or octant selection.
