"""SOC-only subset of Mika Juvela's OT_library.py, adapted 2026-12-14.
See THIRD_PARTY.md for source hashes and changes. GPL-3.0.
Numerical hierarchy construction, sorting, density values and link encoding
follow the archived implementation. No external OT library is imported.
"""
import ctypes
import time
from pathlib import Path
import numpy as np
from numpy import *
import pyopencl as cl
import yt
from .devices import init_cl as InitCL
KERNEL_DIR = Path(__file__).parent / "kernels"

def I2F(i):
    return ctypes.c_float.from_buffer(ctypes.c_int(i)).value


def F2I(x):
    return ctypes.c_int.from_buffer(ctypes.c_float(x)).value


def OT_ReadHierarchyV(filename):
    """
    Usage:
        NX, NY, NZ, LCELLS, OFF, H = OT_ReadHierarchyV(filename)
    Read octtree structure from disk, data and links.
    *** H is a single vector ***
    Input:
        name of the input file
    Returns:
        NX, NY, NZ  = dimensions of the root grid
        LCELLS      = vector, number of cells in each level
        OFF         = offsets to the first cell on each hierarchy level
        H           = the hierarchy structure *** single vector ***
    """
    # print('ReadHierarchy ', filename)
    fp = open(filename, 'r')
    nx, ny, nz, levels, cells = fromfile(fp, np.int32, 5)
    # print('    OT_ReadHierarchy: ', nx, ny, nz, levels, cells)
    LCELLS = np.zeros(levels, np.int32)
    OFF    = np.zeros(levels, np.int32)
    H      = np.zeros(cells,  np.float32)
    for i in range(levels):
        tmp       = fromfile(fp, np.int32, 1)[0]
        LCELLS[i] = tmp
        H[OFF[i]:(OFF[i]+LCELLS[i])] =  fromfile(fp, np.float32, LCELLS[i])
        if (i<levels-1):
            OFF[i+1] = OFF[i] + LCELLS[i]
    print("LCELLS ", LCELLS)
    print("LCELLS %d, CELLS %d, LEVELS %d" % (sum(LCELLS), cells, levels))
    return nx, ny, nz, LCELLS, OFF, H


def OT_WriteHierarchyV(NX, NY, NZ, LCELLS, OFF, H, filename):
    """
    Write hierarchy to file
    Usage:
        OT_WriteHierarchyV(NX, NY, NZ, LCELLS, OFF, H, filename)
    Input:
        NX, NY, NZ   =  dimensions of the root grid
        LCELLS       =  number of cells on each hierarchy level
        OFF          =  offsets for the first cell on each hierarchy level
        H            =  the hierarchy, *** a single vector ***
        filename     =  name of the output file
    """
    fp = open(filename, 'wb')
    np.asarray([NX, NY, NZ, len(LCELLS), sum(LCELLS)], np.int32).tofile(fp)
    levels  = len(LCELLS)
    cells   = sum(LCELLS)
    print("OT_WriteHierarchyV_LOC: %d levels, %d = %.3e cells" % (levels, cells, cells))
    for i in range(levels):
        print("    level %2d   lcells %9d = %.3e" % (i, LCELLS[i], LCELLS[i]))
        np.asarray([LCELLS[i],], np.int32).tofile(fp)
        np.asarray( H[  (OFF[i]) : (OFF[i]+LCELLS[i])  ], np.float32).tofile(fp)
    fp.close()


def I2F_CL(I, GPU=0, PLF=[0,1,2,3,4]):
    """
    Convert integer vector into float vector. As I2F but for vectors and using kernel.
    Input:
       I     =   integer vector (np.int32)
       GPU   =   if GPU>0, use GPU
       PLF   =   list of OpenCL platforms (numbers)
    Return:
       F     =   np.float32 vector with values  F[i] = *(float *)&(I[i])
    """
    N         =  len(I)
    if N == 0:
        return np.empty(0, np.float32)
    platform, device, context, queue, mf = InitCL(GPU, PLF, verbose=True) # OpenCL environment
    LOCAL     =  [4, 32][GPU>0]     # local work group size
    GLOBAL    =  8192*LOCAL
    OPT       = '-D N=%d' % N
    source    =  open(KERNEL_DIR / "kernel_I2F_F2I.c").read()
    program   =  cl.Program(context, source).build(OPT)
    ####
    print('Number of elements in I2F_CL:', N)
    I_buf     =  cl.Buffer(context, mf.READ_ONLY,  4*np.int64(N))
    F_buf     =  cl.Buffer(context, mf.WRITE_ONLY, 4*np.int64(N))
    Fun       =  program.I2F
    cl.enqueue_copy(queue, I_buf, I)
    Fun(queue, [GLOBAL,], [LOCAL,], I_buf, F_buf)
    F         =  np.zeros(N, np.float32)
    cl.enqueue_copy(queue, F, F_buf)
    return F


def OT_points_to_octree(x, y, z, NX, NY, NZ, LEVELS, filename, GPU=0, PLF=[0,1,2,3,4]):
    """
    Make an octree hierarchy based on point data (x, y, z)
    Usage:
        OT_points_to_octree(x, y, z, NX, NY, NZ, LEVELS, filename, GPU=1, PLF=[0,1,2,3,4])
    Input:
        x, y, z    = vectors of point coordinates, in the target octree file root coordinates (0-NX etx.)
        NX, NY, NZ = root grid dimensions for the octree file to be built
        LEVELS     = number of levels in the target octree hierarchy
        filename   = name for the resulting octree file
        GPU        = if GPU>0, use GPU instead of CPU (default GPU=0)
        PLF        = list of possible OpenCL platforms (default PLF=[01,2,3,4])
    Note: 
        If the input points (x,y,z) do not require all LEVELS hierarchy levels, the
        number of levels in the resulting file may be smaller
    """
    print("***** OT_points_to_octree started === %d x %d x %d" % (NX, NY, NZ))
    t000      =  time.time()
    NP        =  np.int64(len(x))
    OFF       =  np.zeros(LEVELS, np.int32)
    LCELLS    =  np.zeros(LEVELS, np.int32)
    LCELLS[0] =  NX*NY*NZ
    # apart from level 0, number of additional parent cells = number of cells / 8
    # LCELLS is not known yet, only that the number of leaf cells is NP
    # each eight leaf cells has one parent cell... but each 8 parent cells may also ave one grandparent
    # => if all cells were on level MAXL, maximum total number of cells would be
    ALLOC     =   np.int64(1.0*NP)
    for l in range(1, LEVELS):
       ALLOC+=   1.0*NP / (8.0**l)
    ALLOC     =  int(ALLOC+128)
    if max(ALLOC, NX*NY*NZ) >= np.iinfo(np.int32).max:
        raise ValueError("Hierarchy exceeds legacy signed int32 indexing")
    H         =  np.ones(ALLOC, np.float32)   # enough space for all cells
    ####
    platform, device, context, queue, mf = InitCL(GPU, PLF, verbose=True) # OpenCL environment
    LOCAL     =  [4, 32][GPU>0]     # local work group size
    GLOBAL    =  4096*LOCAL
    OPT       = '-D NX=%d -D NY=%d -D NZ=%d -D NP=%d' % (NX, NY, NZ, NP)
    source    =  open(KERNEL_DIR / "kernel_points_to_octree.c").read()
    program   =  cl.Program(context, source).build(OPT)
    ####
    print("***** NUMBER OF POINTS  N = %d = %.2e, ALLOC = %d = %.2e  < 1.5*NP = %.2e" % (NP, NP, ALLOC, ALLOC, 1.5*NP))
    OFF_buf   =  cl.Buffer(context, mf.READ_ONLY,  4*LEVELS) 
    LCELLS_buf=  cl.Buffer(context, mf.READ_ONLY,  4*LEVELS) 
    CCX_buf   =  cl.Buffer(context, mf.READ_WRITE, 4*ALLOC)     # cell centres
    CCY_buf   =  cl.Buffer(context, mf.READ_WRITE, 4*ALLOC)     # cell centres
    CCZ_buf   =  cl.Buffer(context, mf.READ_WRITE, 4*ALLOC)     # cell centres
    PX_buf    =  cl.Buffer(context, mf.READ_ONLY,  4*NP)
    PY_buf    =  cl.Buffer(context, mf.READ_ONLY,  4*NP)
    PZ_buf    =  cl.Buffer(context, mf.READ_ONLY,  4*NP)
    H_buf     =  cl.Buffer(context, mf.READ_WRITE, 4*ALLOC)       # cannot be more cells than input points
    # Find cells that are to be refined -- marked with H<0
    # z must be in increasing order !!!
    Split =  program.Split_zorder
    #                            L         PX,   PY,   PZ    H     CCX   CCY   CCZ   OFF   LCELLS
    Split.set_scalar_arg_dtypes([np.int32, None, None, None, None, None, None, None, None, None   ])    
    # Add the next level  L -> L+1, update cell centre coordinates for the child
    AddLevel  = program.AddLevel
    #                               L         H     CC    CC    CC    OFF  LCELLS
    AddLevel.set_scalar_arg_dtypes([np.int32, None, None, None, None, None, None  ])    
    ###
    cl.enqueue_copy(queue, PX_buf,     np.asarray(x, np.float32))
    cl.enqueue_copy(queue, PY_buf,     np.asarray(y, np.float32))
    cl.enqueue_copy(queue, PZ_buf,     np.asarray(z, np.float32))
    cl.enqueue_copy(queue, LCELLS_buf, LCELLS)
    cl.enqueue_copy(queue, OFF_buf,    OFF)
    cl.enqueue_copy(queue, H_buf,      H)
    # all H values are set in Split
    # To initialise root grid coordinates in CC
    RootCoord = program.SetRootCoordinates
    #                                CCX   CCY   CCZ    LCELLS
    RootCoord.set_scalar_arg_dtypes([None, None, None, None])
    RootCoord(queue, [GLOBAL,], [LOCAL,], CCX_buf, CCY_buf, CCZ_buf, LCELLS_buf)

    
    for L in range(LEVELS-1):   #  refine from L -> L+1
        
        print("*****. level %d/%d   %9d - %9d   %9d cells" % (L, LEVELS-1, OFF[L], OFF[L]+LCELLS[L], LCELLS[L]))
        t0 = time.time()        
        # *** Split ***
        print("***** Split ...")
        Split(queue, [GLOBAL,], [LOCAL,], L, PX_buf, PY_buf, PZ_buf, H_buf, CCX_buf, CCY_buf, CCZ_buf, OFF_buf, LCELLS_buf)
        # set H of the split cells to the running index over split cells * -1
        cl.enqueue_copy(queue, H, H_buf)
        queue.finish()
        print("***** Split... done")

        tmp         =  H[OFF[L]:(OFF[L]+LCELLS[L])]
        m           =  nonzero(tmp<=0.0)        # these level L PARENT cells are marked to be split
        LCELLS[L+1] =  8*len(m[0])              # this many CHILD cells on the next level L+1
        OFF[L+1]    =  OFF[L] + LCELLS[L]

        # one cannot put directly -index into H, because float has less significant digits
        # =>  encode  these as  *(float *)(&index) => use -I2F
        I      =   np.asarray(8*arange(len(m[0])), np.int32)  # directly first index of child octet
        F      =   I2F_CL(I, GPU, PLF)
        tmp[m] =  -F
        
        H[OFF[L]:(OFF[L]+LCELLS[L])]  =  tmp    # PARENT cells updated to indicate which will be split
        cl.enqueue_copy(queue, H_buf,      H)
        cl.enqueue_copy(queue, LCELLS_buf, LCELLS)
        cl.enqueue_copy(queue, OFF_buf,    OFF)
        queue.finish()        
        # *** AddLevel ***
        print("***** AddLevel....")
        AddLevel(queue, [GLOBAL,], [LOCAL,], L, H_buf, CCX_buf, CCY_buf, CCZ_buf, OFF_buf, LCELLS_buf)
        queue.finish()        
        print("***** AddLevel.... done")
        
    # run Split on the last level, to fill in 1+index_to_yt_vector in the MAXL leaf nodes
    Split(queue, [GLOBAL,], [LOCAL,], LEVELS-1, PX_buf, PY_buf, PZ_buf, H_buf, CCX_buf, CCY_buf, CCZ_buf, OFF_buf, LCELLS_buf)
    cl.enqueue_copy(queue, H, H_buf)

    # Check if LEVELS has decreased
    m      = nonzero(LCELLS>0)
    LCELLS = LCELLS[m]
    OFF    = OFF[m]
    LEVELS = len(LCELLS)
    
    # write the hierarchy
    fp = open(filename, 'wb')
    np.asarray([NX, NY, NZ, len(LCELLS), sum(LCELLS)], np.int32).tofile(fp)
    for i in range(LEVELS):
        np.asarray([LCELLS[i],], np.int32).tofile(fp)
        np.asarray( H[  (OFF[i]) : (OFF[i]+LCELLS[i])  ], np.float32).tofile(fp)
    fp.close()
                                           
    print("   === OT_points_to_octree finished in %.1f seconds ===" % (time.time()-t000))


def YT2SOC_RAMSES(INPUT, SOCFILE, GPU=False, platforms=[0,1,2,3,4], LOCFILE="", OCTANT=-1, LMAX=None):
    """
    Added in 2024, using the YT library: export RAMSES data to SOC and LOC files.
    Input:
        INPUT     =   RAMSES directory (e.g. ./outpt_00176)
        SOCFILE   =   name for the saved SOC cloud file
        GPU       =   if >0, use GPU instead of CPU (default GPU=False)
        platforms =   list of possible OpenCL platforms (defailt [0,1,2,3,4])
        LOCFILE   =   name of output LOC file (optional).
    Return:
        Nothing is returned but SOCFILE and optionally LOCFILE are written to disk
    Note:
        In the LOC file:
            -  Tkin is set to constant 1.0 (K) and must be rescaled using LOC ini file
            -  SIGMA (microturbulence) is set to constant 1.0 (km/s) and must be
               calculated separately, e.g. using Update_LOC_turbulence()
    """
    if LOCFILE or OCTANT != -1 or LMAX is not None:
        raise ValueError("This pipeline supports full-domain SOC export only")
    print("=== YT2SOC_RAMSES create SOC file===")
    print("--- Read RAMSES coordinates")
    t111     =  time.time()
    if (0):
        ds       =  yt.load(INPUT)
    else:
        fields = [ "Density", "x-velocity", "y-velocity", "z-velocity" ]
        ds       =  yt.load(INPUT, fields=fields)

    if len(set(ds.domain_dimensions)) != 1:
        raise ValueError("Legacy converter requires a cubic root grid")
    metadata = {"density_units": str(ds._get_field_info(("gas", "density")).units), "length_unit": str(ds.length_unit), "root_dimensions": [int(v) for v in ds.domain_dimensions], "max_level": int(ds.max_level)}
    print("Density export: yt gas density, no numerical rescaling", metadata, flush=True)
    ad       =  ds.all_data()
    DIM      =  ds.domain_dimensions[0]
    NX, NY, NZ = DIM, DIM, DIM
    LMAX     =  ds.max_level
    print(" RAMSES domain size: %d x %d x %d, max level %d" % (NX, NY, NZ, LMAX))
    LEVELS   =  LMAX + 1

    if LMAX is None:
        LMAX = ds.max_level
    else:
        LMAX = min(LMAX, ds.max_level)


    if (0):
        x      =  np.asarray(ad["ramses", "x"], np.float32)*DIM   #   [0,DIM] = GL coordinates
        y      =  np.asarray(ad["ramses", "y"], np.float32)*DIM
        z      =  np.asarray(ad["ramses", "z"], np.float32)*DIM
    else:
        l0     =  ds.length_unit  # if not in root-grid units
        x      =  (asarray(ad["ramses", "x"], np.float64)/l0)*DIM
        y      =  (asarray(ad["ramses", "y"], np.float64)/l0)*DIM
        z      =  (asarray(ad["ramses", "z"], np.float64)/l0)*DIM
        # x      =  asarray(x, float32)
        # y      =  asarray(y, float32)
        # z      =  asarray(z, float32)


    cells = len(x)
    print("YT2SOC_RAMSES  OCTANT %2d, %d x %d x %d,  cells %d, %.3e" % (OCTANT, NX, NY, NZ, cells, cells))        
    print(" x  %9.5f %9.5f" % (np.min(x), np.max(x)))
    print(" y  %9.5f %9.5f" % (np.min(y), np.max(y)))
    print(" z  %9.5f %9.5f" % (np.min(z), np.max(z)))

    mo = None
    if (OCTANT>=0):
        NX = NX//2
        NY = NY//2
        NZ = NZ//2
        if   (OCTANT==0):
            mo = nonzero((x<NX)&(y<NY)&(z<NZ))
        elif (OCTANT==1):
            mo = nonzero((x>=NX)&(y<NY)&(z<NZ))
            x -= NX
        elif (OCTANT==2):
            mo = nonzero((x<NX)&(y>=NY)&(z<NZ))
            y -= NY
        elif (OCTANT==3):
            mo = nonzero((x>=NX)&(y>NY)&(z<NZ))
            x -= NX
            y -= NY
        elif (OCTANT==4):
            mo = nonzero((x<NX)&(y<NY)&(z>=NZ))
            z -= NZ
        elif (OCTANT==5):
            mo = nonzero((x>=NX)&(y<NY)&(z>=NZ))
            x -= NX
            z -= NZ
        elif (OCTANT==6):
            mo = nonzero((x<NX)&(y>=NY)&(z>=NZ))
            y -= NY
            z -= NZ
        elif (OCTANT==7):
            mo = nonzero((x>=NX)&(y>NY)&(z>=NZ))
            x -= NX
            y -= NY
            z -= NZ
        #
        x = x[mo]
        y = y[mo]
        z = z[mo]

    x      =  asarray(x, float32)
    y      =  asarray(y, float32)
    z      =  asarray(z, float32)    
    ORD    =  argsort(z)
    x      =  x[ORD]
    y      =  y[ORD]
    z      =  z[ORD]

    cells = len(x)
    print("YT2SOC_RAMSES  OCTANT %2d, %d x %d x %d,  cells %d, %.3e" % (OCTANT, NX, NY, NZ, cells, cells))        
    print(" x  %9.5f %9.5f" % (np.min(x), np.max(x)))
    print(" y  %9.5f %9.5f" % (np.min(y), np.max(y)))
    print(" z  %9.5f %9.5f" % (np.min(z), np.max(z)))

    print("================================================================================")
    print("--- Make SOC hierarchy  =>   OT_points_to_octree...")
    OT_points_to_octree(x, y, z, NX, NY, NZ, LEVELS, SOCFILE, GPU, PLF=platforms)
    print("--- Make SOC hierarchy  =>   OT_points_to_octree ... done")
    print("================================================================================")
        
    del x, y, z
    NX, NY, NZ, LCELLS, OFF, H = OT_ReadHierarchyV(SOCFILE)
    # each leaf H>0.0 is equal to  *(float *)&(1+index_to_yt_vectors)
    m    =  nonzero(H>0.0)     #  int=1  =>  1.401298464324817e-45  !!!
    ind  =  np.zeros(len(m[0]), np.int32)
    for i in range(len(m[0])):           # ind = YT vector indices for leaves.. indices to z-ordered vectors
        ind[i] = F2I( H[m[0][i]] ) - 1   # convert back to YT indices

    if (OCTANT<0):
        rho  =  np.asarray(ad["gas", "density"], np.float32)[ORD]  # reorder to z-order
    else:
        rho  =  np.asarray(ad["gas", "density"], np.float32)[mo][ORD]
                
    H[m] =  rho[ind]
    del rho    
    print("--- Write SOC file")
    t0 = time.time()
    OT_WriteHierarchyV(NX, NY, NZ, LCELLS, OFF, H, SOCFILE)    
    print(" === YT2SOC_RAMSES completed in %.1f seconds ===" % (time.time()-t111))
    

    return metadata
