# Literature brief 3: vascular oxygen simulation at comparable scale, capillary-bed models, grids, DuMux

Read `lit_common.md` in this folder first. The owner asked for a search "to brainstorm additional approaches and to
see if there are existing mathematical methods that exist for vascular simulations at a comparable scale to our work",
wants a fuller comparison of uniform against adaptive grids, and wants DuMux listed as a possible future exploration
(asked whether it could be developed in a Docker container on this Windows machine).

1. Who has simulated tissue oxygen (or other solute) transport coupled to explicit vascular networks at comparable or
   larger scale (many millimetres to whole organ, 1e4 to 1e7 segments), and with which method? Cover at least: the
   Secomb group (Green's method at scale, for example Celaya-Alcala et al. 2021); the Linninger group (Gould, Hartung:
   voxelized or kernel methods for mouse cortex and whole brain); Schmid, Weber, Jenny (ETH); Koch, Helmig, Flemisch
   (DuMux, embedded 1D-3D methods, the distributed-kernel method of Koch, Schneider, Helmig, Jenny 2020); D'Angelo and
   Quarteroni, Cattaneo and Zunino, Possenti, Koeppl, Vidotto, Wohlmuth (1D-3D coupled problems, hybrid models with a
   homogenized capillary bed); Kojic's smeared model; El-Bouri and Payne; Shipley, Smith, Sweeney (homogenization,
   REANIMATE); the Lorthois group (Peyrounette, Berg: arteriolar and venular trees coupled to a continuum capillary
   bed); retinal models with explicit vasculature (Causin, Guidoboni, Harris; Fry, Secomb). For each: what was
   coupled, discretization, treatment of vessels thinner or wider than the mesh, largest problem, hardware and run
   time if stated, code availability.
2. The unresolved capillary bed is our central modeling gap. Which published approaches represent unresolved
   capillaries (homogenized or porous continuum compartment with exchange terms, hybrid discrete-continuum coupling at
   terminal arterioles, synthetic capillary network generation, effective source terms)? Which parameters do they
   need and where do those come from? Which is the smallest faithful addition to a grid solver?
3. Uniform Cartesian grid against adaptive refinement (octree or AMR: p4est, AMReX, Basilisk, OpenVDB/NanoVDB sparse
   grids, Dendro) against unstructured tetrahedral FEM, for diffusion-reaction around embedded vessels at this scale:
   published evidence on accuracy near vessels, cost, GPU suitability, implementation effort. Balanced comparison,
   recommendation, and when adaptivity would start to pay off for our numbers (oxygen gradients over roughly 100 to
   200 um from vessel walls).
4. Line-source coupling accuracy when the vessel is thinner than, comparable to, or wider than the cell, and the
   available corrections (Peaceman well index, Koch's distributed kernel, Gjerde et al. singularity removal, Laurino
   and Zunino). Which is simplest to implement correctly on a uniform finite-volume grid?
5. DuMux: current version, license, what its embedded tissue-perfusion and oxygen examples actually provide, parallel
   scaling, GPU support or not, official Docker images or documented container workflow, and whether developing in a
   Linux container on Docker Desktop for Windows is realistic. Name comparable frameworks with one line each
   (FEniCSx with mixed-dimensional extensions, Firedrake, MOOSE, others).
6. Anything in this literature that should change our plan, or a cheaper route to a credible whole-field oxygen map
   that we have not considered.
