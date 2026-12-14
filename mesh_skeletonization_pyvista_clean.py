'''
dependencies:
- trimesh
- skeletor dev version (pip3 install git+https://github.com/navis-org/skeletor@master)
- numpy
- networkx
- pandas
- pyvista
- fastremap
- pyglet

all can be installed through pip. This script verified with python 3.13
'''


#%% imports
import trimesh as tm
import skeletor as sk
import numpy as np
import networkx as nx
import pandas as pd
import pyvista as pv

#%% skeletonize
# Load the mesh
print('loading mesh...')
mesh = tm.load_mesh(r'alphawrap_004.stl')
# mesh = tm.load_mesh(r'idealized_cna_sw1_fusionstl.stl')

# Scale the mesh by a factor of 0.01 (shrink by 10000 times)
scale_factor = 0.001
scaling_matrix = np.eye(4) * scale_factor
scaling_matrix[3, 3] = 1.0  # keep the homogeneous coordinate unchanged
mesh.apply_transform(scaling_matrix)

# process and skeletonize the mesh
print('processing mesh...')
fixed = sk.pre.fix_mesh(mesh, remove_disconnected=5, inplace=False)
print('skeletonizing mesh...')
skel = sk.skeletonize.by_wavefront(fixed, waves=1, step_size=2)
# skel = sk.skeletonize.by_teasar(fixed, 5)
skel_clean = sk.post.clean_up(skel, mesh=mesh, validate=True)
skel_rbristles = sk.post.remove_bristles(skel_clean)
skel_despiked = sk.post.despike(skel_rbristles,max_spike_length=2, reverse=True)

# print('re-rooting...')
# skel_reroot = skel_despiked.reroot(515) #rerooted because the root should have been 515 after looking at the labeled leaves.
# skel_reroot=skel_despiked.reroot(24)
#re-rooting will retain the original order but will avoid the error that node 0 is connected to multiple nodes when writing the network.dat file.

# final_skel = skel_reroot
final_skel = skel_despiked
skel_despiked.show(mesh=True, background=(0,0,0))

#replace 0 value radius with 100
final_skel.swc['radius'] = final_skel.swc['radius'].replace(0, 100)
# final_skel.swc.to_csv('wavefront_step_2.csv', index=False)

list_of_node_sets = final_skel.get_segments()
print('number of segments: ', len(list_of_node_sets))
print('list of segments: ', list_of_node_sets)

# save each node set as a row in the same csv file
# Transpose the list of node sets to make each node set a column
df = pd.DataFrame(list_of_node_sets).transpose()
print(df.head())

# Specify the CSV file name
csv_file = 'each_column_is_a_branch_of_node_id.csv'

# Write the DataFrame to a CSV file
df.to_csv(csv_file, index=False, header=False)

print(f"Node sets have been saved to {csv_file}")



#%% pyvista plot
print('PLOT WITH LEAVES')
df = final_skel.swc
leafs_df = final_skel.leafs

# Extract points (x, y, z) for the skeleton
points = df[['x', 'y', 'z']].values

# Extract points (x, y, z) for the leaves
leaf_points = leafs_df[['x', 'y', 'z']].values

# Create lines connecting each node to its parent
lines = []
for i, row in df.iterrows():
    if row['parent_id'] != -1:  # Skip the root node (with no parent)
        lines.append([2, int(row['parent_id']), int(row['node_id'])])

point_cloud = pv.PolyData(points)

lines = np.array(lines)
point_cloud.lines = lines.flatten()

plotter = pv.Plotter()
plotter.set_background("black")

# Add the skeleton to the plot
plotter.add_mesh(point_cloud, color="white", line_width=2, render_lines_as_tubes=True)

# Add the leaf points in a different color (e.g., red) with spheres
leaf_cloud = pv.PolyData(leaf_points)
plotter.add_points(leaf_cloud, color="red", point_size=10, render_points_as_spheres=True)

# Show the plot
plotter.show()


#%% pyvista plot with labels

# Create a plotter for visualization of plots with leaves labeled by their index
plotter = pv.Plotter()
plotter.set_background("black")

# Add the skeleton to the plot
plotter.add_mesh(point_cloud, color="white", line_width=2, render_lines_as_tubes=True)

# Add leaf points with direct node ID labels
for i, point in enumerate(leaf_points):
    plotter.add_point_labels([point], [str(leafs_df.iloc[i]['node_id'])], point_size=20, text_color='yellow')

# Show the plot
plotter.show()

# %% write dat code

custom_radius = 10
def write_network_dat_segments_and_nodes(skel, output_file="Network.dat", custom_radius=10,
                                         tissue_points_x=10, tissue_points_y=10, tissue_points_z=10,
                                         outer_bound_distance=100.0, max_segments_per_node=4):
    '''
    Writes a Network.dat file from a skeletonized mesh.
    Args:
        skel (pd.DataFrame): Skeleton object containing the skeletonized network (in pandas DataFrame format)
        output_file (str): Output file name to save the network data (default: "Network.dat")
        custom_radius (float): Custom radius value to use for all segments (default: 10)
        tissue_points_x (int): Number of tissue points in x direction (default: 10)
        tissue_points_y (int): Number of tissue points in y direction (default: 10)
        tissue_points_z (int): Number of tissue points in z direction (default: 10)
        outer_bound_distance (float): Outer bound distance in microns (default: 100.0)
        max_segments_per_node (int): Max allowed number of segments per node (default: 4)
    '''
    max_x = skel.swc['x'].max()
    max_y = skel.swc['y'].max()
    max_z = skel.swc['z'].max()

    def calc_segment_length(row):
        if row['parent_id'] == -1:  # Root node has no parent
            return 0
        parent_node = skel.swc.loc[skel.swc['node_id'] == row['parent_id']].iloc[0]
        return np.sqrt((row['x'] - parent_node['x'])**2 + (row['y'] - parent_node['y'])**2 + (row['z'] - parent_node['z'])**2)

    skel.swc['segment_length'] = skel.swc.apply(calc_segment_length, axis=1)
    max_segment_length = skel.swc['segment_length'].max()

    with open(output_file, 'w') as f:
        # Write header information
        f.write(f"Custom network\n")
        f.write(f"  {max_x:.1f}  {max_y:.1f}  {max_z:.1f}  box dimensions in microns\n")
        f.write(f"  {tissue_points_x}    {tissue_points_y}    {tissue_points_z}		number of tissue points in x,y,z directions\n")
        f.write(f"  {outer_bound_distance:.1f}			outer bound distance (100. in test case)\n")
        f.write(f"  {max_segment_length:.1f}				max. segment length. (5. in test case)\n")
        f.write(f"  {max_segments_per_node}				nodsegm, max. allowed number of segments per node\n")

        # Write segment information
        segments = skel.swc[skel.swc['parent_id'] != -1]
        total_segments = len(segments)
        f.write(f"  {total_segments}              total number of segments\n")
        f.write(" name  type   from   to   diam. rel. flow  hem.\n")

        for idx, row in segments.iterrows():
            from_node = row['parent_id'] + 1 # Convert to 1-based indexing
            to_node = row['node_id'] + 1
            seg_id = row['node_id'] + 1
            diameter = row['radius'] * 2 if custom_radius is None else custom_radius * 2
            relative_flow = 1.0
            hematocrit = 0.40
            f.write(f"    {int(seg_id)}    5     {int(from_node)}   {int(to_node)}  {diameter:.1f}    {relative_flow:.2f}    {hematocrit:.2f}\n")

        # Write node information
        total_nodes = len(skel.swc)
        f.write(f"  {total_nodes}                    total number of nodes\n")
        f.write("name  x     y     z\n")

        for idx, row in skel.swc.iterrows():
            node_id = row['node_id'] + 1
            x, y, z = row['x'], row['y'], row['z']
            f.write(f"{int(node_id)}\t{x:.1f}\t{y:.1f}\t{z:.1f}\n")


# Example usage
print('CUSTOM RADIUS IS ', custom_radius)
write_network_dat_segments_and_nodes(final_skel)
print('dat written')

def write_boundary_nodes(skel, flow=2.0, hct=0.4, po2=50.0, solute=1.0, output_file="Network.dat"):
    '''
    Writes the boundary node information to a Network.dat file, with 1-based indexing for node IDs.
    
    Args:
        skel (Skeleton): Skeleton object containing the skeletonized network
        flow (float): Default flow value for boundary nodes (default: 2.0)
        hct (float): Default hematocrit value for boundary nodes (default: 0.4)
        po2 (float): Default PO2 value for boundary nodes (default: 50.0)
        solute (float): Default solute value for boundary nodes (default: 1.0)
        output_file (str): Output file name to save the network data (default: "Network.dat")
    '''
    boundary_nodes = skel.leafs
    node_list = skel.swc['node_id'].values  # All node IDs
    
    # Validate that all boundary nodes exist in the general node list
    for idx, row in boundary_nodes.iterrows():
        if row['node_id'] not in node_list:
            raise ValueError(f"Boundary node {row['node_id']} not found in the node list!")
    
    # Validate that boundary nodes are connected to exactly one other node
    for idx, row in boundary_nodes.iterrows():
        if len(skel.swc[skel.swc['parent_id'] == row['node_id']]) > 1:
            raise ValueError(f"Boundary node {row['node_id']} is connected to more than one segment!")

    # Write the boundary node information to the file
    with open(output_file, 'a') as f:
        total_boundary_nodes = len(boundary_nodes)
        
        # Write total number of boundary nodes
        f.write(f"  {total_boundary_nodes}  total number of boundary nodes\n")
        f.write("node bctyp press/flow   HD    PO2    solute\n")
        
        # Write boundary node information
        for idx, row in boundary_nodes.iterrows():
            node_id = row['node_id'] + 1  # Convert to 1-based indexing
            bctyp = 2  # Boundary condition type, assuming '2' for now (modify as needed)
            flow = flow  # Default flow value
            hematocrit = hct  # Default hematocrit (HD)
            po2 = po2  # Default PO2 value
            solute = solute  # Default solute value
            
            # Write boundary node information to file
            f.write(f"{int(node_id)}\t{bctyp}\t{flow:.1f}\t{hematocrit:.1f}\t{po2:.1f}\t{solute:.1f}\n")

write_boundary_nodes(final_skel)
print('boundary nodes appended')

# %%
# row where node_id is 883
# skel_despiked.swc[skel_despiked.swc['node_id'] == 883]