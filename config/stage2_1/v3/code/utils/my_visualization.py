import plotly.express as px
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def pc_to_dataframe(pc):
    # point cloud as np.array
    return pd.DataFrame(pc, columns=['x', 'y', 'z'])

def vis_pc(pc):
    df = pc_to_dataframe(pc)

    # Define custom camera settings
    camera = dict(
        eye=dict(x=1.5, y=1.5, z=1.5)  # Move the camera further for a better view
    )
    
    # Create a 3D scatter plot
    fig = px.scatter_3d(df, x='x', y='y', z='z',
                         opacity=0.8,  # Transparency of points
                         # color=df['z'],  # Color by z-axis
                         # color_continuous_scale='viridis'  # Color map
                         )
    
    # Customize layout
    fig.update_layout(
        width=1000,  # Set figure width
        height=800,  # Set figure height
        title="Interactive 3D Point Cloud",  # Title
        scene=dict(
            xaxis_title='X Axis',
            yaxis_title='Y Axis',
            zaxis_title='Z Axis',
            bgcolor="white"  # Set background color
        ),
        margin=dict(l=0, r=0, b=0, t=40),  # Adjust margins
        scene_camera=camera  # Apply custom camera view
    )
    
    # Show plot
    fig.show()


def vis_multiple_pcs(pcs, cols=4, rows=None, point_size=2):
    """
    Visualize multiple point clouds using Plotly in subplots.
    
    Args:
        pcs (np.ndarray): Array of shape (N, P, 3) where N is number of point clouds.
        cols (int): Number of columns in subplot grid.
        rows (int): Number of rows. If None, computed automatically.
        point_size (int): Size of each point in the scatter.
    """
    N = pcs.shape[0]
    rows = rows or int(np.ceil(N / cols))
    
    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{'type': 'scene'} for _ in range(cols)] for _ in range(rows)],
        subplot_titles=[f"PC {i}" for i in range(N)]
    )

    for i in range(N):
        row = i // cols + 1
        col = i % cols + 1
        pc = pcs[i]
        df = pc_to_dataframe(pc)

        scatter = go.Scatter3d(
            x=df['x'], y=df['y'], z=df['z'],
            mode='markers',
            marker=dict(size=point_size, opacity=0.8),
            name=f'PC {i}'
        )

        fig.add_trace(scatter, row=row, col=col)

    fig.update_layout(
        height=rows * 400,
        width=cols * 400,
        title_text="Multiple 3D Point Clouds",
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig.show()

    
    