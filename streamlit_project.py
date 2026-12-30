import io

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import unicodedata
from unidecode import unidecode
from sklearn.metrics.pairwise import cosine_similarity
from sklearn import preprocessing
from sklearn.decomposition import PCA
from mplsoccer import VerticalPitch
from streamlit_option_menu import option_menu
from matplotlib.colors import Normalize
from matplotlib.colors import PowerNorm
from mplsoccer import Radar, PyPizza
from matplotlib.patches import Patch
from matplotlib.lines import Line2D




played_matches_threshold = 10
minutes_threshold = 1000
width_plots = 15
heigth_plots = 6

st.set_page_config(layout="wide")

def find_alt_name(name):
    df = pd.read_csv('utility/alt_names.csv')
    player_df = df.loc[df['name'] == name]
    if len(player_df) == 0:
        player_df = df.loc[df['alt_name'] == name]
        if len(player_df) == 0:
            st.error(f"Alternative name for player {name} not found!")
        else:
            row = player_df.iloc[0]
            alt_name = row['name']
    else:
        row = player_df.iloc[0]
        alt_name = row['alt_name']
    return alt_name

def top_percs(grid, num_x_cells, num_y_cells, top):
    vals = []
    for idx, perc in np.ndenumerate(grid):
        state_start, state_end = idx
        x_start, y_start = divmod(state_start, num_x_cells)
        x_end, y_end = divmod(state_end, num_x_cells)
        if not (x_start == x_end and y_start == y_end) and perc > 0:
            vals.append(perc)
    return np.sort(np.array(vals))[::-1][:top]

def get_similarities(player_id, filename='top8_2526', num_x_cells=30, num_y_cells=30):
    sim_df = pd.read_pickle('grids/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    sim_df = sim_df.loc[sim_df['played_matches'] >= played_matches_threshold]
    player_names = sim_df['player_name']
    player_ids = sim_df['player_id']
    player_pd = sim_df['position']
    if 'league' in sim_df.columns:
        player_leagues = sim_df['league']
    if 'team' in sim_df.columns:
        player_teams = sim_df['team']

    player_df = sim_df.loc[sim_df['player_id'] == player_id]
    if len(player_df)>1:
        st.error("Player has more than one team")
    else:
        player_df = player_df.iloc[0]
    grid = player_df['grid']
    # grid = get_grid(player_id, num_x_cells=num_x_cells, num_y_cells=num_y_cells, filename=filename)
    grid_flat = grid.flatten()
    similarities = []
    for i in sim_df.index:
        grid_compare = sim_df.loc[i]['grid']
        sim = cosine_similarity([grid_flat], [grid_compare])[0][0]
        similarities.append(sim)
    result_df = pd.DataFrame()
    result_df['player_name'] = player_names
    result_df['player_id'] = player_ids
    result_df['position'] = player_pd
    result_df['similarity'] = similarities
    if 'league' in sim_df.columns:
        result_df['league'] = player_leagues
    if 'team' in sim_df.columns:
        result_df['team'] = player_teams
    result_df = result_df.sort_values(by=['similarity'], ascending=False)
    return result_df

def plot_players(player_id, filename='top8_2526', num_x_cells=30, num_y_cells=30):
    sim_df = pd.read_pickle('grids/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    sim_df = sim_df.loc[sim_df['played_matches'] >= played_matches_threshold]
    similarities = get_similarities(player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells)
    similarities = similarities.reset_index()
    similarities = similarities.drop(columns=['index'])
    player_name1 = similarities.loc[0]['player_name']
    # league1 = similarities.loc[0]['league']
    team1 = similarities.loc[0]['team']
    player_name2 = similarities.loc[1]['player_name']
    # league2 = similarities.loc[1]['league']
    team2 = similarities.loc[1]['team']
    sim_2 = round(similarities.loc[1]['similarity'] * 100, 2)
    player_name3 = similarities.loc[2]['player_name']
    # league3 = similarities.loc[2]['league']
    team3 = similarities.loc[2]['team']
    sim_3 = round(similarities.loc[2]['similarity'] * 100, 2)

    compare_df1 = sim_df.loc[sim_df['player_name'].str.lower() == player_name1.lower()].iloc[0]
    grid_flat1 = np.array(compare_df1['grid'])
    grid1 = grid_flat1.reshape(num_x_cells,num_y_cells)

    compare_df2 = sim_df.loc[sim_df['player_name'].str.lower() == player_name2.lower()].iloc[0]
    grid_flat2 = np.array(compare_df2['grid'])
    grid2 = grid_flat2.reshape(num_x_cells,num_y_cells)

    compare_df3 = sim_df.loc[sim_df['player_name'].str.lower() == player_name3.lower()].iloc[0]
    grid_flat3 = np.array(compare_df3['grid'])
    grid3 = grid_flat3.reshape(num_x_cells,num_y_cells)
    # lista delle 3 matrici da plottare (sostituisci con le tue)
    matrices = [grid1, grid2, grid3]
    title1 = player_name1 + " - " + team1
    title2 = player_name2 + " - " + team2 + "\n(Similarity: " + str(sim_2) + "%)"
    title3 = player_name3 + " - " + team3 + "\n(Similarity: " + str(sim_3) + "%)"
    titles = [title1, title2, title3]  # personalizza

    # pitch = VerticalPitch(pitch_type='opta', line_color='black', pitch_color='white', linewidth=1.5)
    pitch = VerticalPitch(pitch_type='opta', line_color='white', pitch_color='none', linewidth=1.5)

    fig, axes = plt.subplots(1, 3, figsize=(width_plots, heigth_plots))
    # fig.subplots_adjust(
    #         # wspace=0.85,
    #         bottom=0.25,
    #         top=0.85
    #     )

    fig.patch.set_alpha(0)
    for ax in axes:
        ax.patch.set_alpha(0)

    x_min, x_max = pitch.dim.left, pitch.dim.right
    y_min, y_max = pitch.dim.bottom, pitch.dim.top
    x_edges = np.linspace(x_min, x_max, num_x_cells + 1)
    y_edges = np.linspace(y_min, y_max, num_y_cells + 1)

    # scala colori condivisa tra le 3 heatmap, così sono confrontabili
    vmin = min(m.min() for m in matrices)
    vmax = max(m.max() for m in matrices)

    for ax, grid, title in zip(axes, matrices, titles):
        pitch.draw(ax=ax)
        stats = {
            'statistic': grid,
            'x_grid': x_edges,
            'y_grid': y_edges,
            'cx': (x_edges[:-1] + x_edges[1:]) / 2,
            'cy': (y_edges[:-1] + y_edges[1:]) / 2,
        }


        dark_blue_red_cmap = LinearSegmentedColormap.from_list(
            'dark_blue_red', ['#0e1117', '#e63946']
        )
        teal_cmap = LinearSegmentedColormap.from_list(
            'teal_cmap', ['#FFFFFF', '#0000FF']  # da teal chiarissimo a teal scuro
        )
        pcm = pitch.heatmap(stats, ax=ax, cmap=dark_blue_red_cmap, edgecolors='none',
                            alpha=0.75, zorder=1, vmin=vmin, vmax=vmax)
        pitch.draw(ax=ax)  # ridisegna le linee sopra
        ax.set_title(title, fontsize=12, color='white')
        

    # fig.colorbar(pcm, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)

    cbar = fig.colorbar(pcm, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)
    cbar.ax.xaxis.set_tick_params(color='white')
    cbar.outline.set_edgecolor('white')
    plt.setp(plt.getp(cbar.ax.axes, 'xticklabels'), color='white')

    # plt.show()
    return fig, similarities

def plot_players_movements(player_id, filename='seriea_2526', num_x_cells=5, num_y_cells=5, top=20):
    # touches_df = pd.read_csv('touches/' + filename + '.csv')
    # touches_df = touches_df.dropna(subset=['endX', 'endY'])
    similarities = get_similarities_movements(player_id=player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells).reset_index()
    similarities = similarities.drop(columns=['index'])
    # st.write(similarities)

    grid_shape = num_x_cells*num_y_cells
    player_name1 = similarities.loc[0]['player_name']
    grid1 = similarities.loc[0]['grid'].reshape((grid_shape,grid_shape))
    league1 = similarities.loc[0]['league']
    team1 = similarities.loc[0]['team']
    player_name2 = similarities.loc[1]['player_name']
    grid2 = similarities.loc[1]['grid'].reshape((grid_shape,grid_shape))
    league2 = similarities.loc[1]['league']
    team2 = similarities.loc[1]['team']
    sim_2 = round(similarities.loc[1]['similarity'] * 100, 2)
    player_name3 = similarities.loc[2]['player_name']
    grid3 = similarities.loc[2]['grid'].reshape((grid_shape,grid_shape))
    league3 = similarities.loc[2]['league']
    team3 = similarities.loc[2]['team']
    sim_3 = round(similarities.loc[2]['similarity'] * 100, 2)


    all_top_vals = np.concatenate([
        top_percs(grid1, num_x_cells, num_y_cells, top),
        top_percs(grid2, num_x_cells, num_y_cells, top),
        top_percs(grid3, num_x_cells, num_y_cells, top),
    ])
    vmin, vmax = all_top_vals.min(), all_top_vals.max()

    # st.write(grid1)
    # st.write(grid1.shape)

    pitch = VerticalPitch(pitch_type='opta', line_color='white', pitch_color='none', linewidth=1.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 9))
    fig.patch.set_alpha(0)
    for ax in axes:
        pitch.draw(ax=ax)
        ax.patch.set_alpha(0)
    axes[0].set_title(f"{player_name1} - {team1}", color='white')
    axes[1].set_title(f"{player_name2} - {team2}\n(Similarity: {str(sim_2)}%)", color='white')
    axes[2].set_title(f"{player_name3} - {team3}\n(Similarity: {str(sim_3)}%)", color='white')
    fig, pcm1 = plot_movements(grid1, fig, axes[0], pitch, num_x_cells, num_y_cells, vmin=vmin, vmax=vmax, top=top)
    fig, pcm2 = plot_movements(grid2, fig, axes[1], pitch, num_x_cells, num_y_cells, vmin=vmin, vmax=vmax, top=top)
    fig, pcm3 = plot_movements(grid3, fig, axes[2], pitch, num_x_cells, num_y_cells, vmin=vmin, vmax=vmax, top=top)

    cbar = fig.colorbar(pcm1, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)
    cbar.ax.xaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'xticklabels'), color='white')
    cbar.outline.set_edgecolor('white')
    
    st.pyplot(fig)
    

    top10 = similarities.iloc[1:11].reset_index(drop=True)
    st.subheader(f"Similarity Top 10 - {player_name1}")

    col_left, col_right = st.columns(2)

    with col_left:
        for i, row in top10.iloc[0:5].iterrows():
            with st.container(border=True):
                st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']} - {row['position']}**")
                st.progress(row['similarity'])
                st.caption(f"**{row['similarity']:.1%}**")
                with st.expander("Compare players"):
                    # st.write(player_name1, row['player_name'])
                    compare_players(player_name1, row['player_name'], filename=filename, num_x_cells_tou=num_x_cells, num_y_cells_tou=num_y_cells, top=top, expander=True, type='movement')

    with col_right:
        for i, row in top10.iloc[5:10].iterrows():
            with st.container(border=True):
                st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']} - {row['position']}**")
                st.progress(row['similarity'])
                st.caption(f"**{row['similarity']:.1%}**")
                with st.expander("Compare players"):
                    compare_players(player_name1, row['player_name'], filename=filename, num_x_cells_tou=num_x_cells, num_y_cells_tou=num_y_cells, top=top, expander=True, type='movement')
                

def plot_movements(grid, fig, ax, pitch, num_x_cells=5, num_y_cells=5, vmin=None, vmax=None, top=20):
    xs = []
    ys = []
    xe = []
    ye = []
    percs = []
    for idx, perc in np.ndenumerate(grid):
        state_start = idx[0]
        state_end = idx[1]
        x_start, y_start = divmod(state_start, num_x_cells)
        x_end, y_end = divmod(state_end, num_x_cells)
        if not (x_start==x_end and y_start==y_end):
            xs.append(x_start)
            ys.append(y_start)
            xe.append(x_end)
            ye.append(y_end)
            percs.append(perc)
        # print(state_start, state_end, (x_start, y_start), (x_end, y_end), perc)

    new_df = pd.DataFrame()
    new_df['x_start'] = xs
    new_df['y_start'] = ys
    new_df['x_end'] = xe
    new_df['y_end'] = ye
    new_df['perc'] = percs
    new_df = new_df.loc[new_df['perc']>0]
    new_df = new_df.sort_values(by=['perc'], ascending=False)
    new_df = new_df.head(top)
    # st.write(new_df)

    teal_cmap = LinearSegmentedColormap.from_list(
                'teal_cmap', ['#FFFFFF', '#00695c']  # da teal chiarissimo a teal scuro
            )

    cell_length = 100/num_x_cells
    cell_offset = cell_length/2

    # norm = Normalize(vmin=vmin, vmax=vmax)
    norm = PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax)

    x_lines = np.linspace(0, 100, num_x_cells+1)[1:-1]
    y_lines = np.linspace(0, 100, num_y_cells+1)[1:-1]
    pitch.lines(x_lines, np.zeros_like(x_lines),
                x_lines, np.full_like(x_lines, 100),
                ax=ax, lw=1, linestyle='--', color='white', alpha=0.3)
    pitch.lines(np.zeros_like(y_lines), y_lines,
                    np.full_like(y_lines, 100), y_lines,
                    ax=ax, lw=1, linestyle='--', color='white', alpha=0.3)


    pcm = pitch.arrows((new_df['x_start']*cell_length)+cell_offset, (new_df['y_start']*cell_length)+cell_offset, (new_df['x_end']*cell_length)+cell_offset, (new_df['y_end']*cell_length)+cell_offset, new_df['perc'], ax=ax,cmap='Reds', width=3, norm=norm)
    return fig, pcm

def get_similarities_movements(player_id, filename='seriea_2526', num_x_cells=5, num_y_cells=5):
    df = pd.read_pickle('grids_movements/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    df = df.loc[df['played_matches'] >= played_matches_threshold]
    # df = pd.read_pickle('grids_movements_h/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    player_names = df['player_name']
    player_ids = df['player_id']
    if 'league' in df.columns:
        player_leagues = df['league']
    # st.write(df)
    if 'teamName' in df.columns:
        player_teams = df['teamName']
    player_df = df.loc[df['player_id'] == player_id]
    if len(player_df)>1:
        st.error("Player has more than one team")
    else:
        player_df = player_df.iloc[0]
    grid = player_df['grid']
    grid_flat = grid.flatten()
    similarities = []
    grids = []
    for i in df.index:
        grid_compare = df.loc[i]['grid']
        grids.append(grid_compare)
        sim = cosine_similarity([grid_flat], [grid_compare])[0][0]
        similarities.append(sim)
    result_df = pd.DataFrame()
    result_df['player_name'] = player_names
    result_df['player_id'] = player_ids
    result_df['similarity'] = similarities
    result_df['grid'] = grids
    if 'league' in df:
        result_df['league'] = player_leagues
    if 'teamName' in df:
        result_df['team'] = player_teams
    result_df = result_df.sort_values(by=['similarity'], ascending=False)
    return result_df

def show_heatmaps(player_team, filename='top5_2526', num_x_cells=30, num_y_cells=30):
    df = pd.read_pickle('grids/' + filename +'_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    # st.write(df)
    df = df.loc[df['played_matches'] >= played_matches_threshold]
    df = df.sort_values(by=['player_name'])
    df["player_name"] = df["player_name"].apply(unidecode)

    # player_name = st.selectbox(
    #     "Search for a Player",
    #     options=df['player_name'],
    #     index=None,
    #     placeholder="Type a Player Name"
    # )

    # if player_name:
    player_name = str.split(player_team, ' - ')[0]
    team = str.split(player_team, ' - ')[1]
    # st.write(df)
    row = df.loc[(df['player_name'].str.lower() == player_name.lower()) & (df['team'] == team)].iloc[0]
    # row = df.loc[df['player_name'].str.lower() == player_name.lower()].iloc[0]
    player_id = row['player_id']
    fig, similarities = plot_players(player_id=player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells)
    st.pyplot(fig)
    # st.write(similarities)
    comparison_groups = {
            'DC': ['DC'],
            'DL': ['DL', 'DML'],
            'DR': ['DR', 'DMR'],
            'DMC': ['DMC', 'MC'],
            'DML': ['DML', 'DL', 'ML'],
            'DMR': ['DMR', 'DR', 'MR'],
            'MC': ['MC', 'DMC', 'AMC'],
            'ML': ['ML', 'DML', 'AML'],
            'MR': ['MR', 'DMR', 'AMR'],
            'AMC': ['AMC', 'MC'],
            'AML': ['AML', 'ML', 'FL'],
            'AMR': ['AMR', 'MR', 'FR'],
            'FR': ['FR', 'MR'],
            'FL': ['FL', 'ML'],
            'FW': ['FW', 'AMC']
        }
    search_pos = row['position']
    compare_positions = comparison_groups[search_pos]
    similarities = similarities.loc[similarities['position'].isin(compare_positions)]
    # st.write(similarities)

    top10 = similarities.iloc[1:11].reset_index(drop=True)
    st.subheader(f"Similarity Top 10 - {player_name}")

    col_left, col_right = st.columns(2)

    with col_left:
        for i, row in top10.iloc[0:5].iterrows():
            with st.container(border=True):
                st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']} - {row['position']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                st.progress(row['similarity'])
                st.caption(f"**{row['similarity']:.1%}**")
                with st.expander("Compare players"):
                    compare_heatmaps(player_name, row['player_name'], df, num_x_cells, num_y_cells, expander=True)
                    # compare_players(player_name, row['player_name'], filename=filename, expander=True, type='heatmap')

    with col_right:
        for i, row in top10.iloc[5:10].iterrows():
            with st.container(border=True):
                st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']} - {row['position']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                st.progress(row['similarity'])
                st.caption(f"**{row['similarity']:.1%}**")
                with st.expander("Compare players"):
                    compare_heatmaps(player_name, row['player_name'], df, num_x_cells, num_y_cells, expander=True)
                    # compare_players(player_name, row['player_name'], filename=filename, expander=True, type='heatmap')
                

def show_movements(num_x_cells=5, num_y_cells=5, top=20, filename='engitager_2526', player_name=None):
    # st.write(filename)
    df = pd.read_pickle('grids_movements/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    df = df.loc[df['played_matches'] >= played_matches_threshold]
    # df = pd.read_pickle('grids_movements_h/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    df = df.sort_values(by=['player_name'])
    df["player_name"] = df["player_name"].apply(unidecode)

    # st.write(df)
    # player_name = st.selectbox(
    #     "Search for a Player",
    #     options=df['player_name'],
    #     index=None,
    #     placeholder="Type a Player Name"
    # )

    # if player_name:
    player_df = df.loc[df['player_name'].str.lower() == player_name.lower()]
    if len(player_df) == 0:
        alt_name = find_alt_name(player_name=player_name)
        player_df = df.loc[df['player_name'].str.lower() == alt_name.lower()]
        if len(player_df) == 0:
            st.error(f"Player {player_name} not found!")
    if len(player_df)>1:
            st.error("Player has more than one team")
    else:
        row = player_df.iloc[0]
    # st.write(row)
    player_id = row['player_id']
    plot_players_movements(player_id=player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells, top=top)
        

def compare_heatmaps(player_name1, player_name2, df, num_x_cells, num_y_cells, expander=False):
    player_name1 = unidecode(player_name1)
    player_name2 = unidecode(player_name2)
    df['player_name'] = df['player_name'].apply(unidecode)
    compare_df1 = df.loc[df['player_name'].str.lower() == player_name1.lower()].iloc[0]
    grid_flat1 = np.array(compare_df1['grid'])
    grid1 = grid_flat1.reshape(num_x_cells,num_y_cells)

    compare_df2 = df.loc[df['player_name'].str.lower() == player_name2.lower()].iloc[0]
    grid_flat2 = np.array(compare_df2['grid'])
    grid2 = grid_flat2.reshape(num_x_cells,num_y_cells)

    matrices = [grid1, grid2]
    title1 = player_name1
    title2 = player_name2
    titles = [title1, title2]

    # pitch = VerticalPitch(pitch_type='opta', line_color='black', pitch_color='white', linewidth=1.5)
    pitch = VerticalPitch(pitch_type='opta', line_color='white', pitch_color='none', linewidth=1.5)

    if expander:
        fig, axes = plt.subplots(1, 2, figsize=(7, 7))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 12))

    fig.patch.set_alpha(0)
    for ax in axes:
        ax.patch.set_alpha(0)

    x_min, x_max = pitch.dim.left, pitch.dim.right
    y_min, y_max = pitch.dim.bottom, pitch.dim.top
    x_edges = np.linspace(x_min, x_max, num_x_cells + 1)
    y_edges = np.linspace(y_min, y_max, num_y_cells + 1)

    # scala colori condivisa tra le 3 heatmap, così sono confrontabili
    vmin = min(m.min() for m in matrices)
    vmax = max(m.max() for m in matrices)

    for ax, grid, title in zip(axes, matrices, titles):
        pitch.draw(ax=ax)
        stats = {
            'statistic': grid,
            'x_grid': x_edges,
            'y_grid': y_edges,
            'cx': (x_edges[:-1] + x_edges[1:]) / 2,
            'cy': (y_edges[:-1] + y_edges[1:]) / 2,
        }


        dark_blue_red_cmap = LinearSegmentedColormap.from_list(
            'dark_blue_red', ['#0e1117', '#e63946']
        )
        teal_cmap = LinearSegmentedColormap.from_list(
            'teal_cmap', ['#FFFFFF', '#0000FF']  # da teal chiarissimo a teal scuro
        )
        pcm = pitch.heatmap(stats, ax=ax, cmap=dark_blue_red_cmap, edgecolors='none',
                            alpha=0.75, zorder=1, vmin=vmin, vmax=vmax)
        pitch.draw(ax=ax)  # ridisegna le linee sopra
        ax.set_title(title, fontsize=12, color='white')
        

    # fig.colorbar(pcm, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)
    cbar = fig.colorbar(pcm, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)
    cbar.ax.xaxis.set_tick_params(color='white')
    cbar.outline.set_edgecolor('white')
    plt.setp(plt.getp(cbar.ax.axes, 'xticklabels'), color='white')
    st.pyplot(fig)

def compare_movements(player_name1, player_name2, df, num_x_cells, num_y_cells, top=20, expander=False):
    player_name1 = unidecode(player_name1)
    player_name2 = unidecode(player_name2)
    # st.write(player_name1)
    compare_df1 = df.loc[df['player_name'].str.lower() == player_name1.lower()]
    # st.write(compare_df1)
    row = compare_df1.iloc[0]
    grid_flat1 = np.array(row['grid'])
    grid1 = grid_flat1.reshape(num_x_cells*num_y_cells,num_y_cells*num_x_cells)

    compare_df2 = df.loc[df['player_name'].str.lower() == player_name2.lower()]
    row = compare_df2.iloc[0]
    grid_flat2 = np.array(row['grid'])
    grid2 = grid_flat2.reshape(num_x_cells*num_y_cells,num_y_cells*num_x_cells)

    all_top_vals = np.concatenate([
        top_percs(grid1, num_x_cells, num_y_cells, top),
        top_percs(grid2, num_x_cells, num_y_cells, top)
    ])
    vmin, vmax = all_top_vals.min(), all_top_vals.max()

    pitch = VerticalPitch(pitch_type='opta', line_color='white', pitch_color='none', linewidth=1.5)
    if expander:
        fig, axes = plt.subplots(1, 2, figsize=(7, 7))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 12))
    fig.patch.set_alpha(0)
    for ax in axes:
        pitch.draw(ax=ax)
        ax.patch.set_alpha(0)
    axes[0].set_title(player_name1, color='white')
    axes[1].set_title(player_name2, color='white')
    fig, pcm1 = plot_movements(grid1, fig, axes[0], pitch, num_x_cells, num_y_cells, vmin=vmin, vmax=vmax, top=top)
    fig, pcm2 = plot_movements(grid2, fig, axes[1], pitch, num_x_cells, num_y_cells, vmin=vmin, vmax=vmax, top=top)

    cbar = fig.colorbar(pcm1, ax=axes, shrink=0.6, orientation='horizontal', pad=0.05)
    cbar.ax.xaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'xticklabels'), color='white')
    cbar.outline.set_edgecolor('white')
    
    st.pyplot(fig)

     
def show_combined(player_name, filename, num_x_cells=5, num_y_cells=5, top=20):
    # st.write(player_name)
    df_hea = pd.read_pickle('grids/' + filename + '_30_30.pkl')
    df_hea = df_hea.loc[df_hea['played_matches'] >= played_matches_threshold]
    df_hea["player_name"] = df_hea["player_name"].apply(unidecode)

    df_43 = pd.read_csv('43to7/stats_sofa_under.csv')
    df_43 = df_43.loc[df_43['position'] != 'GK']
    # df_43 = df_43.loc[df_43['minutes'] >= minutes_threshold]
    df_43 = df_43.loc[df_43['games'] >= played_matches_threshold]
    df_43['player'] = df_43['player'].apply(unidecode)
    df_43['player_team'] = df_43['player'] + ' - ' + df_43['team']
    df_43 = df.sort_values(by=['player_team'])
    
    # df_tou = pd.read_pickle('grids_movements/' + filename + '_' + str(num_x_cells) + '_' + str(num_y_cells) + '.pkl')
    # df_hea = df_hea.loc[df_hea['played_matches'] >= played_matches_threshold]
    # df_tou["player_name"] = df_tou["player_name"].apply(unidecode)
    # st.write(df_hea)
    # st.write(df_tou)
    player, team = str.split(player_name, " - ")
    

    player_name_hea = player
    player_name_43 = player

    player_df = df_hea.loc[df_hea['player_name'].str.lower() == player_name_hea.lower()]
    # st.write(player_name_hea)
    # st.write(df_hea)
    # st.write(player_df)
    if len(player_df) == 0:
        alt_name = find_alt_name(name=player_name_hea)
        player_df = df_hea.loc[df_hea['player_name'].str.lower() == alt_name.lower()]
        if len(player_df) == 0:
            st.error(f"Player {player_name} not found!")
    if len(player_df)>1:
        st.error("Player has more than one team")
    else:
        row = player_df.iloc[0]
    player_id = row['player_id']
    sim_mov = get_similarities(player_id=player_id, filename=filename)
    # st.write(sim_mov)


    player_df = df_43.loc[df_43['player'].str.lower() == player_name_43.lower()]
    if len(player_df) == 0:
        alt_name = find_alt_name(name=player_name_43)
        player_df = df_43.loc[df_43['player'].str.lower() == alt_name.lower()]
        if len(player_df) == 0:
            st.error(f"Player {player_name_43} not found!")
    if len(player_df)>1:
        st.error("Player has more than one team")
    else:
        row = player_df.iloc[0]
    # st.write(row)
    df_standard = standardize_df(df_43, sofa_under=True, minutes=1000)
    df_pca, cont_df, loadings = apply_pca(df_standard, sofa_under=True)
    sim_df, sim_43 = get_distances(player_name_43, df_pca, sofa_under=True)
    sim_43 = sim_43.reset_index(drop=True)
    # st.write(sim_df_pos)
    d50 = sim_43["distance"].median()
    p = 2

    sim_43["similarity"] = 100 / (1 + (sim_43["distance"] / d50) ** p)

    # player_id = row['player_id']
    # sim_tou = get_similarities_movements(player_id=player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells)

    # st.write(player_name_hea, player_name_tou)
    sim_mov['player'] = sim_mov['player_name'].apply(unidecode)
    # st.write(sim_mov.head())
    # st.write(sim_43.head())
    

    merged = sim_mov.merge(
        sim_43,
        on=['player'],
        suffixes=('_movement', '_43to7')
    )
    
    merged['similarity_43to7'] = merged['similarity_43to7']/100
    merged['similarity_mixed'] = (merged['similarity_movement'] + merged['similarity_43to7'])/2
    merged = merged.sort_values(by=['similarity_mixed'], ascending=False).reset_index()
    merged = merged.drop(columns=['index'])
    merged = merged[['player', 'league', 'team_43to7', 'position_43to7', 'similarity_mixed', 'similarity_movement', 'similarity_43to7', 'player_id']]
    # st.write(merged)

    top10 = merged.iloc[1:11].reset_index(drop=True)
    st.subheader(f"Similarity Top 10 - {player}")

    col_left, col_right = st.columns(2)

    with col_left:
        for i, row in top10.iloc[0:5].iterrows():
            with st.container(border=True):
                # st.markdown(f"**#{i+1} — {row['player_name']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                st.markdown(f"**#{i+1} — {row['player']} - {row['team_43to7']} - {row['position_43to7']}**")
                st.progress(row['similarity_mixed'])
                st.caption(f"**{row['similarity_mixed']:.1%}** ({row['similarity_movement']:.1%} Heatmaps, {row['similarity_43to7']:.1%} Metrics)")
                with st.expander("Compare players"):
                    compare_players(player_name_hea, row['player'], filename=filename, top=top, sim_43=sim_43, df_43=df_43, expander=True)

    with col_right:
        for i, row in top10.iloc[5:10].iterrows():
            with st.container(border=True):
                # st.markdown(f"**#{i+1} — {row['player_name']}**")
                # st.markdown(f"**#{i+1} — {row['player_name']} - {row['team']}**")
                st.markdown(f"**#{i+1} — {row['player']} - {row['team_43to7']} - {row['position_43to7']}**")
                st.progress(row['similarity_mixed'])
                st.caption(f"**{row['similarity_mixed']:.1%}** ({row['similarity_movement']:.1%} Heatmaps, {row['similarity_43to7']:.1%} Metrics)")
                with st.expander("Compare players"):
                    compare_players(player_name_hea, row['player'], filename=filename, top=top, sim_43=sim_43, df_43=df_43, expander=True)

def standardize_df(df, sofa_under=False, minutes=1000):
    if sofa_under:
        df = df.loc[df['position'] != 'GK']
        df = df.loc[df['games'] >= played_matches_threshold]
        # df = df.loc[df['minutes'] >= 1000]
    else:
        df = df.loc[df['minutes'] >= minutes]
        df = df.loc[(df['pos'] != 'GK') & (df['pos'] != 'GK S')]
        df = df.dropna(subset=['pos'])
    df = df.reset_index(drop=True)
    scaler = preprocessing.StandardScaler()
    if sofa_under:
        data_df = df.drop(columns=['player', 'league', 'team', 'position', 'games', 'minutes', 'nineties', 'player_team'])
    else:
        data_df = df.drop(columns=['player', 'player_norm', 'team', 'pos', 'minutes', 'ninety_s', 'games'])
    if 'player_name' in data_df.columns:
        data_df = data_df.drop(columns=['player_name'])
    standard_df = scaler.fit_transform(data_df)
    standard_df = pd.DataFrame(standard_df, columns=data_df.columns)
    if sofa_under:
        standard_df.insert(0, 'player', df['player'])
        standard_df.insert(0, 'league', df['league'])
        standard_df.insert(2, 'team', df['team'])
        standard_df.insert(3, 'position', df['position'])
        standard_df.insert(4, 'games', df['games'])
        standard_df.insert(5, 'minutes', df['minutes'])
        standard_df.insert(6, 'nineties', df['nineties'])
    else:
        standard_df.insert(0, 'player', df['player'])
        standard_df.insert(0, 'player_norm', df['player_norm'])
        standard_df.insert(2, 'team', df['team'])
        standard_df.insert(3, 'pos', df['pos'])
        standard_df.insert(4, 'minutes', df['minutes'])
        standard_df.insert(5, 'ninety_s', df['ninety_s'])
        standard_df.insert(6, 'games', df['games'])
    return standard_df

def apply_pca(df_standard, sofa_under=False):
    if sofa_under:
        df_pca = df_standard.drop(columns=['player', 'league', 'team', 'position', 'games', 'minutes', 'nineties'])
    else:
        df_pca = df_standard.drop(columns=['player', 'player_norm', 'team', 'pos', 'minutes', 'ninety_s', 'games'])
    pca = PCA(n_components=7)
    data_pca = pca.fit_transform(df_pca)
    data_pca = pd.DataFrame(data_pca)
    if sofa_under:
        data_pca.insert(0, 'player', df_standard['player'])
        data_pca.insert(1, 'league', df_standard['league'])
        data_pca.insert(2, 'team', df_standard['team'])
        data_pca.insert(3, 'position', df_standard['position'])
        data_pca.insert(4, 'games', df_standard['games'])
        data_pca.insert(5, 'minutes', df_standard['minutes'])
        data_pca.insert(6, 'nineties', df_standard['nineties'])
    else:
        data_pca.insert(0, 'player', df_standard['player'])
        data_pca.insert(1, 'player_norm', df_standard['player_norm'])
        data_pca.insert(2, 'team', df_standard['team'])
        data_pca.insert(3, 'pos', df_standard['pos'])
        data_pca.insert(4, 'minutes', df_standard['minutes'])
        data_pca.insert(5, 'ninety_s', df_standard['ninety_s'])
        data_pca.insert(6, 'games', df_standard['games'])

    cont_df = pd.DataFrame()
    feature_names = df_pca.columns
    cont0 = []
    cont1 = []
    cont2 = []
    cont3 = []
    cont4 = []
    cont5 = []
    cont6 = []
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    for i in range(len(feature_names)):
        # print(f"Feature: {feature_names[i]}, Loadings: {loadings[i]}")
        cont0.append(loadings[i][0])
        cont1.append(loadings[i][1])
        cont2.append(loadings[i][2])
        cont3.append(loadings[i][3])
        cont4.append(loadings[i][4])
        cont5.append(loadings[i][5])
        cont6.append(loadings[i][6])
    cont_df['feature'] = feature_names
    cont_df['cont_0'] = cont0
    cont_df['cont_1'] = cont1
    cont_df['cont_2'] = cont2
    cont_df['cont_3'] = cont3
    cont_df['cont_4'] = cont4
    cont_df['cont_5'] = cont5
    cont_df['cont_6'] = cont6
    # print(f"PCA Explained Variance: {pca.explained_variance_ratio_}")
    # print(f"PCA Explained Variance Sum: {pca.explained_variance_ratio_.sum():.2%}")


    loading_matrix = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[
            'PC1', 'PC2', 'PC3',
            'PC4', 'PC5', 'PC6', 'PC7'
        ]
    )

    loading_matrix['loading_strength'] = np.sqrt(
        (loading_matrix ** 2).sum(axis=1)
    )

    loading_matrix.sort_values(
        'loading_strength',
        ascending=False
    )
    return data_pca, cont_df, loading_matrix

def get_distances(player_name, df_pca, sofa_under=False, expander=True, player_team=None):
    
    if sofa_under:
        df_pca['player'] = df_pca['player'].apply(unidecode)
        search_row = df_pca.loc[df_pca['player'] == player_name]
        if len(search_row)>1:
            search_team = str.split(player_team, " - ")[1]
            search_row = search_row.loc[search_row['team'] == search_team]
    else:
        search_row = df_pca.loc[df_pca['player_norm'] == player_name]
    dist_df = pd.DataFrame()
    players = []
    distances = []
    cos_sims = []
    teams = []
    positions = []

    

    # for i in tqdm(df_pca.index, "Computing distances"):
    for i in df_pca.index:
        compare_row = df_pca.loc[i]
        if sofa_under:
            search_player = search_row['player']
            compare_player = compare_row['player']
            compare_team = compare_row['team']
            compare_pos = compare_row['position']
        else:
            search_player = search_row['player_norm']
            compare_player = compare_row['player_norm']
            compare_team = compare_row['team']
            compare_pos = compare_row['pos']
        search_data = search_row[[0, 1, 2, 3, 4, 5, 6]].to_numpy(dtype=float)
        compare_data = compare_row[[0, 1, 2, 3, 4, 5, 6]].to_numpy(dtype=float)
        distance = np.linalg.norm(search_data - compare_data)
        cos_sim = cosine_similarity(search_data.reshape(1, -1), compare_data.reshape(1, -1))[0][0]
        # print(f"Distance between {search_player} and {compare_player}: {distance}")
        players.append(compare_player)
        distances.append(distance)
        cos_sims.append(cos_sim)
        teams.append(compare_team)
        positions.append(compare_pos)

    
    
    dist_df['player'] = players
    dist_df['team'] = teams
    dist_df['position'] = positions
    dist_df['distance'] = distances
    dist_df['cosine_similarity'] = cos_sims
    dist_df = dist_df.sort_values(by=['distance'], ascending=True)
    dist_df = dist_df.reset_index(drop=True)
    dist_df['rank_distance'] = dist_df['distance'].rank(method='min')
    dist_df['rank_cosine_similarity'] = dist_df['cosine_similarity'].rank(ascending=False, method='min')
    dist_df['rank_distance'] = dist_df['rank_distance'].astype(int)
    dist_df['rank_cosine_similarity'] = dist_df['rank_cosine_similarity'].astype(int)

    if sofa_under==True:
        search_pos = search_row['position'].iloc[0]
        # print(search_pos, type(search_pos))
        # dist_df_pos = dist_df.loc[dist_df['position'] == search_pos]
        if expander:
            comparison_groups = {
                    'DC': ['DC'],
                    'DL': ['DL', 'DML'],
                    'DR': ['DR', 'DMR'],
                    'DMC': ['DMC', 'MC'],
                    'DML': ['DML', 'DL', 'ML'],
                    'DMR': ['DMR', 'DR', 'MR'],
                    'MC': ['MC', 'DMC', 'AMC'],
                    'ML': ['ML', 'DML', 'AML'],
                    'MR': ['MR', 'DMR', 'AMR'],
                    'AMC': ['AMC', 'MC'],
                    'AMR': ['AMR', 'MR', 'FR'],
                    'AML': ['AML', 'ML', 'FL'],
                    'FR': ['FR', 'MR'],
                    'FL': ['FL', 'ML'],
                    'FW': ['FW', 'AMC']
                }
            
            compare_positions = comparison_groups[search_pos]
            dist_df_pos = dist_df.loc[dist_df['position'].isin(compare_positions)]
        else:
            dist_df_pos = dist_df
        dist_df_pos['rank_distance'] = dist_df_pos['distance'].rank(method='min')
        dist_df_pos['rank_cosine_similarity'] = dist_df_pos['cosine_similarity'].rank(ascending=False, method='min')
        dist_df_pos['rank_distance'] = dist_df_pos['rank_distance'].astype(int)
        dist_df_pos['rank_cosine_similarity'] = dist_df_pos['rank_cosine_similarity'].astype(int)
        return dist_df, dist_df_pos

    return dist_df

def show_metric_html(metric, l_value, r_value, l_name, r_name):

        max_value = max(abs(l_value), abs(r_value))

        if max_value == 0:
            l_width = 0
            r_width = 0
        else:
            l_width = abs(l_value) / max_value * 100
            r_width = abs(r_value) / max_value * 100

        html_block = (
            '<div style="'
            'background-color:#181B24; '
            'border-radius:12px; '
            'padding:16px; '
            'margin-bottom:16px; '
            'font-family:Arial,sans-serif;'
            '">'

                # METRICA
                f'<div style="'
                f'color:white; '
                f'font-size:15px; '
                f'font-weight:bold; '
                f'margin-bottom:12px;'
                f'">'
                    f'{metric}'
                f'</div>'

                # PLAYER 1
                '<div style="display:flex; align-items:center; margin-bottom:8px;">'

                    f'<div style="'
                    f'width:130px; '
                    f'min-width:130px; '
                    f'color:white; '
                    f'font-size:12px; '
                    f'font-weight:bold; '
                    f'padding-right:8px; '
                    f'white-space:nowrap; '
                    f'overflow:hidden; '
                    f'text-overflow:ellipsis;'
                    f'">'
                        f'{l_name}'
                    f'</div>'

                    '<div style="'
                    'flex:1; '
                    'height:28px; '
                    'background-color:#292D38; '
                    'border-radius:6px; '
                    'overflow:hidden;'
                    '">'

                        f'<div style="'
                        f'width:{l_width:.1f}%; '
                        f'height:28px; '
                        f'background-color:#6366F1; '
                        f'color:white; '
                        f'display:flex; '
                        f'align-items:center; '
                        f'justify-content:flex-end; '
                        f'padding-right:8px; '
                        f'box-sizing:border-box; '
                        f'font-size:11px; '
                        f'font-weight:bold;'
                        f'">'
                            f'{l_value:.3f}'
                        f'</div>'

                    '</div>'

                '</div>'

                # PLAYER 2
                '<div style="display:flex; align-items:center;">'

                    f'<div style="'
                    f'width:130px; '
                    f'min-width:130px; '
                    f'color:white; '
                    f'font-size:12px; '
                    f'font-weight:bold; '
                    f'padding-right:8px; '
                    f'white-space:nowrap; '
                    f'overflow:hidden; '
                    f'text-overflow:ellipsis;'
                    f'">'
                        f'{r_name}'
                    f'</div>'

                    '<div style="'
                    'flex:1; '
                    'height:28px; '
                    'background-color:#292D38; '
                    'border-radius:6px; '
                    'overflow:hidden;'
                    '">'

                        f'<div style="'
                        f'width:{r_width:.1f}%; '
                        f'height:28px; '
                        f'background-color:#14B8A6; '
                        f'color:white; '
                        f'display:flex; '
                        f'align-items:center; '
                        f'justify-content:flex-end; '
                        f'padding-right:8px; '
                        f'box-sizing:border-box; '
                        f'font-size:11px; '
                        f'font-weight:bold;'
                        f'">'
                            f'{r_value:.3f}'
                        f'</div>'

                    '</div>'

                '</div>'

            '</div>'
        )

        return html_block

def compare_43to7(l_player, r_player, df_standard, descriptions):
    # st.write(l_player)
    # st.write(r_player)
    l_player_name = l_player['player']
    l_player_team = l_player['team']
    l_player_row = df_standard.loc[(df_standard['player'] == l_player_name) & (df_standard['team'] == l_player_team)]
    # st.write(l_player_row)
    l_player_row = l_player_row.drop(columns=['league', 'player', 'team', 'position', 'games', 'minutes', 'nineties'])
    l_player_row = l_player_row.reset_index(drop=True)

    r_player_name = r_player['player']
    r_player_team = r_player['team']
    r_player_row = df_standard.loc[(df_standard['player'] == r_player_name) & (df_standard['team'] == r_player_team)]
    # st.write(r_player_row)
    r_player_row = r_player_row.drop(columns=['league', 'player', 'team', 'position', 'games', 'minutes', 'nineties'])
    r_player_row = r_player_row.reset_index(drop=True)

    diff = np.abs(l_player_row - r_player_row)
    # st.write(diff)
    top5 = diff.iloc[0].sort_values().head(5)
    # st.write(top10)

    top5_metrics = top5.index.tolist()

    

    # st.write(top10_metrics)
    l_row = df.loc[(df['player'] == l_player_name) & (df['team'] == l_player_team)]
    r_row = df.loc[(df['player'] == r_player_name) & (df['team'] == r_player_team)]
    # st.write(l_row['player'].iloc[0], r_row['player'].iloc[0])
    # for metric in top10_metrics:
    #     l_value = round(l_row[metric].iloc[0], 3)
    #     r_value = round(r_row[metric].iloc[0], 3)
    #     st.write(metric, l_value, r_value)


    for metric in top5_metrics:

        l_value = float(l_row[metric].iloc[0])
        r_value = float(r_row[metric].iloc[0])

        st.markdown(
            show_metric_html(
                descriptions[metric],
                l_value,
                r_value,
                l_player_name,
                r_player_name
            ),
            unsafe_allow_html=True
        )

def compute_scores(df, player):
    defense_cols = ['aerials_won_pct', 'ball_recoveries_per90', 'blocked_shots_per90', 'clearances_per90', 'dribbled_past_per90', 'fouls_per90', 'ground_duels_won_pct', 'interceptions_per90', 'kilometers_per90', 'possession_won_att_third_per90', 'sprints_per90', 'tackles_per90']
    creation_cols = ['attempt_assists_per90', 'big_chances_created_per90', 'chipped_passes_pct', 'chipped_passes_per90', 'crosses_pct', 'crosses_per90', 'key_passes_per90', 'long_balls_pct', 'long_balls_per90', 'pass_completion_pct', 'pass_final_third_per90', 'passes_per90', 'xA_per90', 'xGBuildup_per90', 'xGChain_per90']
    possession_cols = ['dispossessed_per90', 'dribbles_pct', 'fouled_per90', 'possession_lost_per90', 'touches_per90']
    shooting_cols = ['avg_shot_distance', 'big_chances_missed_per90', 'goal_conversion_pct', 'npxG_per90', 'npxG_per_shot', 'shots_per90', 'shots_inside_box_per90', 'shots_outside_box_per90', 'shots_on_target_pct', 'shots_on_target_per90']
    # st.write(df)
    comparison_groups = {
        'DC': ['DC'],
        'DL': ['DL', 'DML'],
        'DR': ['DR', 'DMR'],
        'DMC': ['DMC', 'MC'],
        'DML': ['DML', 'DL', 'ML'],
        'DMR': ['DMR', 'DR', 'MR'],
        'MC': ['MC', 'DMC', 'AMC'],
        'ML': ['ML', 'DML', 'AML'],
        'MR': ['MR', 'DMR', 'AMR'],
        'AMC': ['AMC', 'MC'],
        'AMR': ['AMR', 'MR', 'FR'],
        'AML': ['AML', 'ML', 'FL'],
        'FR': ['FR', 'MR'],
        'FL': ['FL', 'ML'],
        'FW': ['FW', 'AMC']
    }

    compare_positions = comparison_groups[player['position']]
    # st.write("Positions to Compare:", compare_positions)
    df_pos = df.loc[df['position'].isin(compare_positions)]
    # st.write(df_pos)
    df_standard_pos = standardize_df(df_pos, sofa_under=True, minutes=1000)

    df_standard_pos = df_standard_pos.copy()

    # colonne che devono essere invertite
    df_standard_pos["dribbled_past_per90"] *= -1
    df_standard_pos["dispossessed_per90"] *= -1
    df_standard_pos["possession_lost_per90"] *= -1
    

    df_standard_pos['defense_raw'] = df_standard_pos[defense_cols].mean(axis=1)
    df_standard_pos["defense_score"] = (
        df_standard_pos["defense_raw"].rank(pct=True) * 100
    )
    df_standard_pos['creation_raw'] = df_standard_pos[creation_cols].mean(axis=1)
    df_standard_pos["creation_score"] = (
        df_standard_pos["creation_raw"].rank(pct=True) * 100
    )
    df_standard_pos['possession_raw'] = df_standard_pos[possession_cols].mean(axis=1)
    df_standard_pos["possession_score"] = (
        df_standard_pos["possession_raw"].rank(pct=True) * 100
    )
    df_standard_pos['shooting_raw'] = df_standard_pos[shooting_cols].mean(axis=1)
    df_standard_pos["shooting_score"] = (
        df_standard_pos["shooting_raw"].rank(pct=True) * 100
    )
    # st.write(df_standard_pos)
    player_row = df_standard_pos.loc[df_standard_pos['player'] == player['player']]
    # st.write(player_row[['player', 'league', 'team', 'position', 'defense_score', 'creation_score', 'possession_score', 'shooting_score']])
    stats = {
        "player": player_row['player'].iloc[0],
        "league": player_row['league'].iloc[0],
        "team": player_row['team'].iloc[0],
        "position": player_row['position'].iloc[0],
        "defense": player_row['defense_score'].iloc[0],
        "creation": player_row['creation_score'].iloc[0],
        "possession": player_row['possession_score'].iloc[0],
        "shooting": player_row['shooting_score'].iloc[0],
    }
    # st.write(stats)
    return stats


def compare_radars(l_stats, r_stats):

    params = ['Defense', 'Creation', 'Possession', 'Shooting']

    l_values = [
        int(l_stats['defense']),
        int(l_stats['creation']),
        int(l_stats['possession']),
        int(l_stats['shooting'])
    ]

    r_values = [
        int(r_stats['defense']),
        int(r_stats['creation']),
        int(r_stats['possession']),
        int(r_stats['shooting'])
    ]

    N = len(params)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    l_values += l_values[:1]
    r_values += r_values[:1]
    angles += angles[:1]
    fig, ax = plt.subplots(
        figsize=(5, 5),
        subplot_kw=dict(polar=True)
    )

    # Primo giocatore
    ax.plot(
        angles, r_values,
        linewidth=2,
        label='Player 1',
        color='#EA580C' 
    )
    ax.fill(angles, r_values, color='#EA580C', alpha=0.15)

    # Secondo giocatore
    ax.plot(
        angles, l_values,
        linewidth=2,
        label='Player 2',
        color='#2563EB'
    )
    ax.fill(angles, l_values, color='#2563EB', alpha=0.15)

    # Etichette
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(params, color='white', fontsize=11)

    # Scala 0-100
    ax.set_ylim(0, 100)
    ax.set_yticks([])
    ax.set_yticklabels([], fontsize=8)

    ax.grid(alpha=0.3)

    ax.spines['polar'].set_visible(False)
    ax.tick_params(axis='x', pad=12)

    
    

    color_1 = '#2563EB'
    color_2 = '#EA580C'

    base_offset = 10
    extra_offset = 8
    threshold = 15

    for angle, val1, val2 in zip(
        angles[:-1], l_values[:-1], r_values[:-1]
    ):
        distance = abs(val1 - val2)

        offset = base_offset + max(
            0, extra_offset * (1 - distance / threshold)
        )

        # Direzione radiale
        dx = np.cos(angle)
        dy = np.sin(angle)

        # Direzione tangenziale
        tx = -np.sin(angle)
        ty = np.cos(angle)

        # Player 1: spostamento radiale + tangenziale
        ax.annotate(
            str(val1),
            xy=(angle, val1),
            xytext=(
                dx * 4 + tx * offset,
                dy * 4 + ty * offset
            ),
            textcoords='offset points',
            color='white',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color_1,
                edgecolor='none'
            ),
            zorder=10
        )

        # Player 2: spostamento opposto
        ax.annotate(
            str(val2),
            xy=(angle, val2),
            xytext=(
                dx * 4 - tx * offset,
                dy * 4 - ty * offset
            ),
            textcoords='offset points',
            color='white',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color_2,
                edgecolor='none'
            ),
            zorder=10
        )



    # Legenda e titolo
    # plt.title('Player Comparison', color='white', size=15, pad=25)
    # plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    legend = ax.legend(
        handles=[
            plt.Line2D(
                [0], [0],
                color='#2563EB',
                lw=3,
                label=l_stats['player']
            ),
            plt.Line2D(
                [0], [0],
                color='#EA580C',
                lw=3,
                label=r_stats['player']
            )
        ],
        loc='lower center',
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False,
        fontsize=10
    )
    for text in legend.get_texts():
            text.set_color('white')

    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    st.pyplot(fig, transparent=True)


    # =========================================================
    # CALCOLO DEI PARAMETRI DA SPOSTARE
    # =========================================================

    # threshold = 5

    # params_offset = []

    # for l_val, r_val in zip(l_values, r_values):

    #     difference = abs(l_val - r_val)

    #     if difference <= threshold:
    #         params_offset.append(True)
    #     else:
    #         params_offset.append(False)

    # # =========================================================
    # # SETUP PIZZA
    # # =========================================================

    # pizza = PyPizza(
    #     params=params,
    #     background_color='none',       # SFONDO TRASPARENTE
    #     straight_line_color='white',
    #     straight_line_lw=1,
    #     last_circle_lw=0,
    #     other_circle_color='white',
    #     other_circle_ls='-',
    #     other_circle_lw=1
    # )

    # # =========================================================
    # # PRIMO GIOCATORE
    # # =========================================================

    # fig, ax = pizza.make_pizza(
    #     figsize=(8, 8),

    #     values=l_values,

    #     kwargs_values=dict(
    #         color='#FFFFFF',
    #         fontsize=9,
    #         bbox={
    #             'edgecolor': '#034694',
    #             'facecolor': '#034694',
    #             'boxstyle': 'round, pad=.2',
    #             'lw': 1
    #         }
    #     ),

    #     kwargs_slices=dict(
    #         facecolor='#034694',
    #         edgecolor='#034694',
    #         linewidth=1,
    #         alpha=0.25                 # PIÙ TRASPARENTE
    #     ),

    #     kwargs_params=dict(
    #         color='#FFFFFF',
    #         fontsize=10,
    #         fontproperties='monospace'
    #     )
    # )

    # # =========================================================
    # # SECONDO GIOCATORE
    # # =========================================================

    # pizza.make_pizza(
    #     values=r_values,

    #     kwargs_values=dict(
    #         color='#FFFFFF',
    #         fontsize=9,
    #         bbox={
    #             'edgecolor': '#FF0000',
    #             'facecolor': '#FF0000',
    #             'boxstyle': 'round, pad=.2',
    #             'lw': 1
    #         }
    #     ),

    #     kwargs_slices=dict(
    #         facecolor='#FF0000',
    #         edgecolor='#FF0000',
    #         linewidth=1,
    #         alpha=0.25                 # PIÙ TRASPARENTE
    #     ),

    #     kwargs_params=dict(
    #         color='#FFFFFF',
    #         fontsize=10,
    #         fontproperties='monospace'
    #     ),

    #     ax=ax
    # )

    # # =========================================================
    # # SPOSTA LE ETICHETTE DEI VALORI CHE SI SOVRAPPONGONO
    # # =========================================================

    # pizza.adjust_texts(
    #     params_offset=params_offset,
    #     offset=-0.17
    # )

    # # =========================================================
    # # AVVICINA DEFENSE E POSSESSION AL GRAFICO
    # # =========================================================

    # # Le label dei parametri sono contenute in ax.texts.
    # # L'ordine segue quello di params:
    # #
    # # 0 = Defense
    # # 1 = Creation
    # # 2 = Possession
    # # 3 = Shooting

    # param_texts = ax.texts[-4:]

    # # Defense
    # x, y = param_texts[0].get_position()
    # param_texts[0].set_position((x, y - 0.08))

    # # Possession
    # x, y = param_texts[2].get_position()
    # param_texts[2].set_position((x, y + 0.08))

    # # =========================================================
    # # LEGENDA
    # # =========================================================

    # legend = ax.legend(
    #     handles=[
    #         plt.Line2D(
    #             [0], [0],
    #             color='#034694',
    #             lw=3,
    #             label=l_stats['player']
    #         ),
    #         plt.Line2D(
    #             [0], [0],
    #             color='#FF0000',
    #             lw=3,
    #             label=r_stats['player']
    #         )
    #     ],
    #     loc='lower center',
    #     bbox_to_anchor=(0.5, -0.12),
    #     ncol=2,
    #     frameon=False,
    #     fontsize=10
    # )

    # # Colore del testo della legenda
    # for text in legend.get_texts():
    #     text.set_color('white')

    # # =========================================================
    # # MARGINI
    # # =========================================================

    # fig.subplots_adjust(
    #     top=0.9,
    #     bottom=0.15,
    #     left=0.15,
    #     right=0.85
    # )

    # # =========================================================
    # # SFONDO FIGURA TRASPARENTE
    # # =========================================================

    # fig.patch.set_alpha(0)
    # ax.patch.set_alpha(0)

    # # =========================================================
    # # STREAMLIT
    # # =========================================================

    # buf = io.BytesIO()
    # fig.savefig(buf, format="png", transparent=True, dpi=300)
    # st.image(buf)


def compare_radars_ax(ax, l_stats, r_stats, title):

    params = ['Defense', 'Creation', 'Possession', 'Shooting']

    l_values = [
        int(l_stats['defense']),
        int(l_stats['creation']),
        int(l_stats['possession']),
        int(l_stats['shooting'])
    ]

    r_values = [
        int(r_stats['defense']),
        int(r_stats['creation']),
        int(r_stats['possession']),
        int(r_stats['shooting'])
    ]

    N = len(params)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    l_values += l_values[:1]
    r_values += r_values[:1]
    angles += angles[:1]

    # Primo giocatore
    ax.plot(
        angles, r_values,
        linewidth=2,
        label='Player 1',
        color='#EA580C' 
    )
    ax.fill(angles, r_values, color='#EA580C', alpha=0.15)

    # Secondo giocatore
    ax.plot(
        angles, l_values,
        linewidth=2,
        label='Player 2',
        color='#2563EB'
    )
    ax.fill(angles, l_values, color='#2563EB', alpha=0.15)

    # Etichette
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(params, color='white', fontsize=11)

    # Scala 0-100
    ax.set_ylim(0, 100)
    ax.set_yticks([])
    ax.set_yticklabels([], fontsize=8)

    ax.grid(alpha=0.3)

    ax.spines['polar'].set_visible(False)
    ax.tick_params(axis='x', pad=12)

    
    

    color_1 = '#2563EB'
    color_2 = '#EA580C'

    base_offset = 10
    extra_offset = 8
    threshold = 15

    for angle, val1, val2 in zip(
        angles[:-1], l_values[:-1], r_values[:-1]
    ):
        distance = abs(val1 - val2)

        offset = base_offset + max(
            0, extra_offset * (1 - distance / threshold)
        )

        # Direzione radiale
        dx = np.cos(angle)
        dy = np.sin(angle)

        # Direzione tangenziale
        tx = -np.sin(angle)
        ty = np.cos(angle)

        # Player 1: spostamento radiale + tangenziale
        ax.annotate(
            str(val1),
            xy=(angle, val1),
            xytext=(
                dx * 4 + tx * offset,
                dy * 4 + ty * offset
            ),
            textcoords='offset points',
            color='white',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color_1,
                edgecolor='none'
            ),
            zorder=10
        )

        # Player 2: spostamento opposto
        ax.annotate(
            str(val2),
            xy=(angle, val2),
            xytext=(
                dx * 4 - tx * offset,
                dy * 4 - ty * offset
            ),
            textcoords='offset points',
            color='white',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color_2,
                edgecolor='none'
            ),
            zorder=10
        )



    # Legenda e titolo
    # plt.title('Player Comparison', color='white', size=15, pad=25)
    # plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    legend = ax.legend(
        handles=[
            plt.Line2D(
                [0], [0],
                color='#2563EB',
                lw=3,
                label=l_stats['player']
            ),
            plt.Line2D(
                [0], [0],
                color='#EA580C',
                lw=3,
                label=r_stats['player']
            )
        ],
        loc='lower center',
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=10
    )
    for text in legend.get_texts():
            text.set_color('white')

    ax.patch.set_alpha(0)
    ax.set_title(title, color='white')
    # st.pyplot(fig, transparent=True)  
    return ax 


def player_radar_ax(ax, stats, title):

    params = ['Defense', 'Creation', 'Possession', 'Shooting']

    values = [
        int(stats['defense']),
        int(stats['creation']),
        int(stats['possession']),
        int(stats['shooting'])
    ]

    # Chiudiamo il radar
    N = len(params)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()

    values += values[:1]
    angles += angles[:1]

    color = '#2563EB'

    # Radar
    ax.plot(
        angles, values,
        linewidth=2,
        color=color
    )

    ax.fill(
        angles, values,
        color=color,
        alpha=0.15
    )

    # Etichette degli assi
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        params,
        color='white',
        fontsize=11
    )

    # Scala 0-100
    ax.set_ylim(0, 100)
    ax.set_yticks([])
    ax.set_yticklabels([])

    ax.grid(alpha=0.3)
    ax.spines['polar'].set_visible(False)
    ax.tick_params(axis='x', pad=12)

    # Etichette dei valori
    for angle, value in zip(angles[:-1], values[:-1]):

        # Spostamento radiale verso l'esterno
        dx = np.cos(angle)
        dy = np.sin(angle)

        ax.annotate(
            str(value),
            xy=(angle, value),
            xytext=(dx * 5, dy * 5),
            textcoords='offset points',
            color='white',
            fontsize=9,
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.3',
                facecolor=color,
                edgecolor='none'
            ),
            zorder=10
        )

    # Titolo
    ax.set_title(
        title,
        color='white',
        fontsize=12,
        pad=25
    )

    ax.patch.set_alpha(0)

    return ax


def plot_three_radars(player_stats, top10, df):
    compare_1 = top10.loc[0]
    compare_2 = top10.loc[1]
    compare_3 = top10.loc[2]
    title_player = f"{player_stats['player']} - {player_stats['team']}"
    title_1 = f"{compare_1['player']} - {compare_1['team']}\n(Similarity: {compare_1['similarity']:.2f}%)"
    title_2 = f"{compare_2['player']} - {compare_2['team']}\n(Similarity: {compare_2['similarity']:.2f}%)"
    # st.write(title_1)
    # st.write(player_stats)
    stats_1 = compute_scores(df, compare_1)
    stats_2 = compute_scores(df, compare_2)
    stats_3 = compute_scores(df, compare_3)
    # st.write(stats_1, stats_2, stats_3)
    fig, axes = plt.subplots(
        1, 3,
        figsize=(width_plots, heigth_plots),
        subplot_kw=dict(polar=True)
    )

    fig.subplots_adjust(
        wspace=0.55,
        bottom=0.25,
        top=0.85
    )
    player_radar_ax(axes[0], player_stats, title_player)
    # compare_radars_ax(axes[0], player_stats, stats_1, title_1)
    compare_radars_ax(axes[1], player_stats, stats_2, title_1)
    compare_radars_ax(axes[2], player_stats, stats_3, title_2)
    fig.patch.set_alpha(0)
    st.pyplot(fig)



def show_43to7(df, player_team):

    descriptions = {
        'aerials_won_pct': 'Aerial Duels Won %',
        'attempt_assists_per90': 'Assist Attempts (Per90)',
        'avg_shot_distance': 'Average Shot Distance',
        'ball_recoveries_per90': 'Ball Recoveries (Per90)',
        'big_chances_created_per90': 'Big Chances Created (Per90)',
        'big_chances_missed_per90': 'Big Chances Missed (Per90)',
        'blocked_shots_per90': 'Blocked Shots (Per90)',
        'chipped_passes_pct': 'Chipped Passes %',
        'chipped_passes_per90': 'Chipped Passes (Per90)',
        'clearances_per90': 'Clearances (Per90)',
        'crosses_pct': 'Accurate Crosses %',
        'crosses_per90': 'Attempted Crosses (Per90)',
        'dispossessed_per90': 'Dispossessed (Per90)',
        'dribbled_past_per90': 'Dribbled Past (Per90)',
        'dribbles_pct': 'Successful Dribbles %',
        'dribbles_per90': 'Attempted Dribbles (Per90)',
        'fouled_per90': 'Fouls Received (Per90)',
        'fouls_per90': 'Fouls Committed (Per90)',
        'goal_conversion_pct': 'Goal Conversion %',
        'ground_duels_won_pct': 'Ground Duels Won %',
        'interceptions_per90': 'Interceptions (Per90)',
        'key_passes_per90': 'Key Passes (Per90)',
        'kilometers_per90': 'Kilometers Covered (Per90)',
        'long_balls_pct': 'Accurate Long Balls %',
        'long_balls_per90': 'Attempted Long Balls (Per90)',
        'npxG_per90': 'npxG (Per90)',
        'npxG_per_shot': 'npxG per Shot',
        'pass_completion_pct': 'Pass Completion %',
        'pass_final_third_per90': 'Passes in the Final Third (Per90)',
        'passes_per90': 'Attempted Passes (Per90)',
        'possession_lost_per90': 'Lost Possessions (Per90)',
        'possession_won_att_third_per90': 'Possessions Won in the Attacking Third (Per90)',
        'shots_inside_box_per90': 'Shots Inside the Box (Per90)',
        'shots_on_target_pct': 'Shots on Target %',
        'shots_on_target_per90': 'Shots on Target (Per90)',
        'shots_outside_box_per90': 'Shots Outside the Box (Per90)',
        'shots_per90': 'Attempted Shots (Per90)',
        'sprints_per90': 'Sprints (Per90)',
        'tackles_per90': 'Tackles (Per90)',
        'touches_per90': 'Touches (Per90)',
        'xA_per90': 'Expected Assists (Per90)',
        'xGBuildup_per90': 'xGBuildup (Per90)',
        'xGChain_per90': 'xGChain (Per90)'
    }


    player_name = str.split(player_team, ' - ')[0]
    team = str.split(player_team, ' - ')[1]
    player_row = df.loc[(df['player'] == player_name) & (df['team'] == team)]
    # st.write(player_row)
    df_standard = standardize_df(df, sofa_under=True, minutes=1000)
    df_pca, cont_df, loadings = apply_pca(df_standard, sofa_under=True)
    sim_df, sim_df_pos = get_distances(player_name, df_pca, sofa_under=True, player_team=player_team)
    sim_df_pos = sim_df_pos.reset_index(drop=True)
    # st.write(sim_df_pos)
    d50 = sim_df_pos["distance"].median()
    p = 2

    sim_df_pos["similarity"] = 100 / (1 + (sim_df_pos["distance"] / d50) ** p)
    # st.write(sim_df_pos)
    l_player = sim_df_pos.loc[0]
    r_player = sim_df_pos.loc[1]

    

    

    # st.header(f"Most similar player (in the same position group): {r_player['player']} ({r_player['similarity']/100:.1%})")
    # st.write("Closer stats:")


    l_player_stats = compute_scores(df, l_player)
    r_player_stats = compute_scores(df, r_player)

    # st.write(l_player)
    # st.write(r_player)
    # st.write(l_player_stats)
    # st.write(r_player_stats)

    # compare_radars(l_player_stats, r_player_stats)

    # compare_43to7(l_player=l_player, r_player=r_player, df_standard=df_standard, descriptions=descriptions)
    
    top10 = sim_df_pos.iloc[1:11].reset_index(drop=True)

    # st.write(top10)

    plot_three_radars(l_player_stats, top10, df)
    
    st.subheader(f"Similarity Top 10 - {player_name}")

    col_left, col_right = st.columns(2)
    
    with col_left:
        for i, row in top10.iloc[0:5].iterrows():
            with st.container(border=True):
                # st.markdown(f"**#{i+1} — {row['player_name']}**")
                # st.markdown(f"**#{i+1} — {row['player']} - {row['team']}**")
                st.markdown(f"**#{i+1} — {row['player']} - {row['team']} - {row['position']}**")
                st.progress(row['similarity']/100)
                st.caption(f"**{row['similarity']/100:.1%}**")
                # st.caption(f"**{row['similarity_mixed']:.1%}** ({row['similarity_movement']:.1%} Heatmaps, {row['similarity_touch']:.1%} Movements)")
                with st.expander("Compare players"):
                    # compare_players(player_name_hea, row['player_name'], filename=filename, num_x_cells_tou=num_x_cells, num_y_cells_tou=num_y_cells, top=top, expander=True)
                    # st.write("Closer Stats:")
                    # compare_43to7(l_player, row, df_standard, descriptions)
                    r_player_stats = compute_scores(df, row)
                    
                    compare_radars(l_player_stats, r_player_stats)

    with col_right:
        for i, row in top10.iloc[5:10].iterrows():
            with st.container(border=True):
                # st.markdown(f"**#{i+1} — {row['player_name']}**")
                # st.markdown(f"**#{i+1} — {row['player']} - {row['team']}**")
                st.markdown(f"**#{i+1} — {row['player']} - {row['team']} - {row['position']}**")
                # st.progress(row['similarity_mixed'])
                # st.caption(f"**{row['similarity_mixed']:.1%}** ({row['similarity_movement']:.1%} Heatmaps, {row['similarity_touch']:.1%} Movements)")
                st.progress(row['similarity']/100)
                st.caption(f"**{row['similarity']/100:.1%}**")
                with st.expander("Compare players"):
                    # compare_players(player_name_hea, row['player_name'], filename=filename, num_x_cells_tou=num_x_cells, num_y_cells_tou=num_y_cells, top=top, expander=True)
                    # st.write("Closer Stats:")
                    # compare_43to7(l_player, row, df_standard, descriptions)
                    r_player_stats = compute_scores(df, row)

                                        
                    compare_radars(l_player_stats, r_player_stats)
    
    
    
def compare_players(player_name1, player_name2, filename, sim_43=None, df_43=None, num_x_cells_hea=30, num_y_cells_hea=30, top=20, expander=False, type='full'):
    # st.write(player_name1, player_name2)
    if not expander:
        player1, team1 = str.split(player_name1, " - ")
        player2, team2 = str.split(player_name2, " - ")
        player_name1_43 = player1
        player_name1_hea = player1
    else:

        # player_name1_43 = player1
        player_name1_43 = player_name1
        player_name1_hea = player_name1
        # player_name1_43 = player_name1
        # st.write(player_name1_43, player_name1_hea)

    df_hea = pd.read_pickle('grids/' + filename + '_' + str(num_x_cells_hea) + '_' + str(num_y_cells_hea) + '.pkl')
    df_hea = df_hea.loc[df_hea['played_matches'] >= played_matches_threshold]
    df_hea["player_name"] = df_hea["player_name"].apply(unidecode)
    player_df = df_hea.loc[df_hea['player_name'].str.lower() == player_name1_hea.lower()]
    if len(player_df) == 0:
        alt_name = find_alt_name(name=player_name1_hea)
        player_df = df_hea.loc[df_hea['player_name'].str.lower() == alt_name.lower()]
        if len(player_df) == 0:
            st.error(f"Player {player_name} not found!")
        player_name1_hea = alt_name
    if len(player_df)>1:
        st.error("Player has more than one team")
        
    
    if expander:
        if not expander:
            st.subheader("Heatmap Comparison")
        compare_heatmaps(player_name1_hea, player_name2, df_hea, num_x_cells_hea, num_y_cells_hea, expander=expander)
        if not expander:
            st.subheader("Metrics Comparison")
        l_player = sim_43.loc[sim_43['player'] == player_name1_43].iloc[0]
        r_player = sim_43.loc[sim_43['player'] == player_name2].iloc[0]
        l_stats = compute_scores(df_43, l_player)
        r_stats = compute_scores(df_43, r_player)
        # st.write(l_player)
        # st.write(r_player)
        compare_radars(l_stats, r_stats)
    
    else:
        # st.write(player_name1_hea, player2)
        player_df = df_hea.loc[df_hea['player_name'] == player_name1_hea]
        if len(player_df)>1:
            st.error("Player has more than one team")
        else:
            player_df = player_df.iloc[0]
        player_id = player_df['player_id']
        sim_mov = get_similarities(player_id=player_id, filename=filename)
        sim_mov['player_name'] = sim_mov['player_name'].apply(unidecode)

        df_43 = pd.read_csv('43to7/stats_sofa_under.csv')
        df_43 = df_43.loc[df_43['position'] != 'GK']
        df_43 = df_43.loc[df_43['games'] >= played_matches_threshold]
        # df_43 = df_43.loc[df_43['minutes'] >= minutes_threshold]
        df_43['player'] = df_43['player'].apply(unidecode)
        df_43['player_team'] = df_43['player'] + ' - ' + df_43['team']
        df_43 = df.sort_values(by=['player_team'])

        player_df = df_43.loc[df_43['player'].str.lower() == player_name1_43.lower()]
        if len(player_df) == 0:
            alt_name = find_alt_name(name=player_name1_43)
            player_df = df_43.loc[df_43['player'].str.lower() == alt_name.lower()]
            if len(player_df) == 0:
                st.error(f"Player {player_name1_43} not found!")
        if len(player_df)>1:
            st.error("Player has more than one team")
        else:
            row = player_df.iloc[0]
        # st.write(row)
        df_standard = standardize_df(df_43, sofa_under=True, minutes=1000)
        df_pca, cont_df, loadings = apply_pca(df_standard, sofa_under=True)
        sim_df, sim_43 = get_distances(player_name1_43, df_pca, sofa_under=True, expander=False)
        sim_43 = sim_43.reset_index(drop=True)
        # st.write(sim_df_pos)
        d50 = sim_43["distance"].median()
        p = 2
    
        sim_43["similarity"] = 100 / (1 + (sim_43["distance"] / d50) ** p)
    
        # player_id = row['player_id']
        # sim_tou = get_similarities_movements(player_id=player_id, filename=filename, num_x_cells=num_x_cells, num_y_cells=num_y_cells)
    
        # st.write(player_name_hea, player_name_tou)
        sim_mov['player'] = sim_mov['player_name'].apply(unidecode)

        # st.write(sim_mov)
        # st.write(sim_tou)

        merged = sim_mov.merge(
            sim_43,
            on=['player'],
            suffixes=('_movement', '_43to7')
        )
        
        merged['similarity_43to7'] = merged['similarity_43to7']/100
        merged['similarity_mixed'] = (merged['similarity_movement'] + merged['similarity_43to7'])/2
        merged = merged.sort_values(by=['similarity_mixed'], ascending=False).reset_index()
        merged = merged.drop(columns=['index'])
        merged = merged[['player', 'league', 'team_43to7', 'position_43to7', 'similarity_mixed', 'similarity_movement', 'similarity_43to7', 'player_id']]
        # st.write(sim_mov)
        # st.write(sim_43)
        # st.write(merged)
        merged = merged.loc[merged['player'] == player2].iloc[0]
        hea_sim = merged['similarity_movement']
        met_sim = merged['similarity_43to7']
        mix_sim = merged['similarity_mixed']
        # st.write(merged)

        left, center, right = st.columns(3)

        with left:
            # st.write(f"Heatmap Similarity: {hea_sim:.1%}")
            st.markdown(
                f"""
                <div style="text-align: center;">
                    <div style="font-size: 3rem; font-weight: 700; color: #1f77b4; line-height: 1;">
                        {round(hea_sim*100, 2)}%
                    </div>
                    <div style="font-size: 0.9rem; color: gray; margin-top: 4px;">
                        <b>Heatmap</b> Similarity
                    </div>
                """,
                unsafe_allow_html=True
            )
        with center:
            # st.write(f"Movement Similarity: {tou_sim:.1%}")
            st.markdown(
                f"""
                <div style="text-align: center;">
                    <div style="font-size: 3rem; font-weight: 700; color: #1f77b4; line-height: 1;">
                        {round(met_sim*100, 2)}%
                    </div>
                    <div style="font-size: 0.9rem; color: gray; margin-top: 4px;">
                        <b>Metrics</b> Similarity
                    </div>
                """,
                unsafe_allow_html=True
            )
        with right:
            # st.write(f"Heatmap Similarity: {mix_sim:.1%}")
            st.markdown(
                f"""
                <div style="text-align: center;">
                    <div style="font-size: 3rem; font-weight: 700; color: #ff2b2b; line-height: 1;">
                        {round(mix_sim*100, 2)}%
                    </div>
                    <div style="font-size: 0.9rem; color: gray; margin-top: 4px;">
                        <b>Total</b> Similarity
                    </div>
                """,
                unsafe_allow_html=True
            )
        
        if not expander:
            st.subheader("Heatmap Comparison")
        compare_heatmaps(player_name1_hea, player2, df_hea, num_x_cells_hea, num_y_cells_hea, expander=expander)
        if not expander:
            st.subheader("Metrics Comparison")
        l_player = sim_43.loc[sim_43['player'] == player_name1_hea].iloc[0]
        r_player = sim_43.loc[sim_43['player'] == player2].iloc[0]
        l_stats = compute_scores(df_43, l_player)
        r_stats = compute_scores(df_43, r_player)
        # st.write(l_player)
        # st.write(r_player)
        compare_radars(l_stats, r_stats)
        

   
    
    
    # compare_movements(player_name1_tou, player_name2, df_tou, num_x_cells_tou, num_y_cells_tou, top=top, expander=expander)
    

def metrics():

    # -------------------------
    # Custom CSS
    # -------------------------
    st.markdown("""
    <style>

    /* Main expander styling */
    div[data-testid="stExpander"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 14px;
        overflow: hidden;
        margin-bottom: 12px;
        background: transparent;
        transition: border-color 0.2s ease;
    }

    div[data-testid="stExpander"]:hover {
        border-color: rgba(128, 128, 128, 0.5);
    }

    /* Expander title */
    div[data-testid="stExpander"] details summary {
        padding: 13px 16px;
    }

    div[data-testid="stExpander"] details summary p {
        font-size: 16px !important;
        font-weight: 650 !important;
        letter-spacing: 0.2px;
    }

    /* Metric items */
    .metric-item {
        display: flex;
        align-items: center;
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.08);
        border-radius: 9px;
        padding: 10px 13px;
        margin-bottom: 7px;

        font-family: inherit;
        font-size: 14px;
        font-weight: 500;
        letter-spacing: 0.15px;
        line-height: 1.4;

        color: var(--text-color);
        transition: all 0.2s ease;
    }

    .metric-item:hover {
        background: rgba(128, 128, 128, 0.14);
        transform: translateX(3px);
    }

    /* Colored dot */
    .metric-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 12px;
        flex-shrink: 0;
        box-shadow: 0 0 6px currentColor;
    }

    /* Category subtitle */
    .category-description {
        font-size: 13px;
        font-weight: 400;
        color: #9ca3af;
        letter-spacing: 0.2px;
        margin-bottom: 17px;
    }

    </style>
    """, unsafe_allow_html=True)


    # -------------------------
    # Metrics
    # -------------------------
    metrics_data = {
        "Creation": {
            "icon": "🎯",
            "color": "#38bdf8",
            "items": [
                'Attempt Assists (Per 90)',
                'Big Chances Created (Per 90)',
                'Chipped Passes Percentage',
                'Chipped Passes (Per 90)',
                'Crosses Percentage',
                'Crosses (Per 90)',
                'Key Passes (Per 90)',
                'Long Balls Percentage',
                'Long Balls (Per 90)',
                'Successful Passes Percentage',
                'Passes in the Final Third (Per 90)',
                'Passes (Per 90)',
                'xA (Per 90)',
                'xGBuildup (Per 90)',
                'xGChain (Per 90)'
            ]
        },

        "Shooting": {
            "icon": "🥅",
            "color": "#fb923c",
            "items": [
                'Average Shot Distance',
                'Big Chances Missed (Per 90)',
                'Goal Conversion Percentage',
                'npxG (Per 90)',
                'npxG (Per Shot)',
                'Shots (Per 90)',
                'Shots Inside the Box (Per 90)',
                'Shots Outside the Box (Per 90)',
                'Shots on Target Percentage',
                'Shots on Target (Per 90)'
            ]
        },

        "Possession": {
            "icon": "⚡",
            "color": "#a78bfa",
            "items": [
                'Dispossessions (Per 90)',
                'Successful Dribbles Percentage',
                'Drawn Fouls (Per 90)',
                'Lost Possessions (Per 90)',
                'Touches (Per 90)'
            ]
        },

        "Defense": {
            "icon": "🛡️",
            "color": "#34d399",
            "items": [
                'Successful Aerial Duels Percentage',
                'Ball Recoveries (Per 90)',
                'Blocked Shots (Per 90)',
                'Clearances (Per 90)',
                'Dribbled Past (Per 90)',
                'Committed Fouls (Per 90)',
                'Successful Ground Duels Percentage',
                'Interceptions (Per 90)',
                'Kilometers Covered (Per 90)',
                'Won Possession in the Attacking Third (Per 90)',
                'Sprints (Per 90)',
                'Tackles (Per 90)'
            ]
        }
    }


    # -------------------------
    # Rendering function
    # -------------------------
    def render_metric_expander(category, data):

        icon = data["icon"]
        color = data["color"]
        items = data["items"]

        with st.expander(
            f"{icon}   {category}   ·   {len(items)} metrics",
            expanded=False
        ):

            metric_html = ""

            for item in items:
                metric_html += f"""
                <div class="metric-item">
                    <div class="metric-dot"
                         style="background: {color};
                                color: {color};">
                    </div>
                    <span>{item}</span>
                </div>
                """

            st.markdown(
                metric_html,
                unsafe_allow_html=True
            )


    # -------------------------
    # Main section
    # -------------------------
    st.markdown("### 📊 Metrics used in this project")

    st.markdown(
        """
        <div class="category-description">
            Explore the performance metrics grouped by analytical category.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        render_metric_expander("Creation", metrics_data["Creation"])
        render_metric_expander("Possession", metrics_data["Possession"])

    with col2:
        render_metric_expander("Shooting", metrics_data["Shooting"])
        render_metric_expander("Defense", metrics_data["Defense"])

    
    
    

st.title("43to7 - Metrics and Heatmaps Similarity")
st.subheader("Search for a player in order to find the most similar players!")
st.write("Last Update: December 30th, 2026")

st.info(f"This project runs a similarity algorithm, based on player heatmaps and metrics. \nData are taken from the 2025/26 season of the top 5 European Leagues (England, Spain, Italy, Germany, France).   \nComparisons are made between players with at least {played_matches_threshold} matches played during the season in the domestic league.")





# df = pd.read_pickle('grids/top5_2526_30_30.pkl')
# df = pd.read_pickle('grids/bpl_2526_30_30.pkl')
# df = df.loc[df['played_matches'] >= played_matches_threshold]
# df = df.sort_values(by=['player_name'])
# df["player_name"] = df["player_name"].apply(unidecode)


df = pd.read_csv('43to7/stats_sofa_under.csv')
df = df.loc[df['position'] != 'GK']
df = df.loc[df['games'] >= played_matches_threshold]
# df = df.loc[df['minutes'] >= minutes_threshold]
df['player'] = df['player'].apply(unidecode)
df['player_team'] = df['player'] + ' - ' + df['team']
df = df.sort_values(by=['player_team'])


# df['description'] = df['player_name'] + " - " + df['team']

# st.write(df)

player_name = st.selectbox(
    "Search for a Player",
    # options=df['player_name'],
    options=df['player_team'],
    index=None,
    placeholder="Type a Player Name"
)

if player_name:

    # player_string = str.split(player_name, " - ")
    # player_name = player_string[0]
    # player_team = player_string[1]
    # st.write(player_name)
    sim_choice = option_menu(None, ['43to7', 'Heatmap Similarity', 'Combined Similarity', 'Compare Players'],icons=['1-circle', '2-circle', '3-circle', '4-circle'], 
        default_index=0, orientation="horizontal")

    if sim_choice == "43to7":
        metrics()
        show_43to7(df, player_name)
    elif sim_choice == 'Heatmap Similarity':
        show_heatmaps(player_team=player_name, filename='top5_2526')
    elif sim_choice == 'Movement Similarity':
        wide_movements = st.checkbox('Wider Movements')
        more_movements = st.checkbox('Show More Movements')
        if wide_movements:
            num_x_cells = 5
            num_y_cells = 5
        else:
            num_x_cells = 7
            num_y_cells = 7
        if more_movements:
            top = 20
        else:
            top = 10
        show_movements(num_x_cells=num_x_cells, num_y_cells=num_y_cells, top=top, player_name=player_name, filename='top5_2526')
    elif sim_choice == 'Combined Similarity':
        show_combined(player_name, filename='top5_2526')
    elif sim_choice == 'Compare Players':
        pickle = pd.read_pickle('grids/top5_2526_30_30.pkl')
        pickle = pickle.loc[pickle['played_matches'] >= played_matches_threshold]
        pickle = pickle.sort_values(by=['player_name'])
        pickle["player_name"] = pickle["player_name"].apply(unidecode)
        df['player_name'] = df['player_team'].str.split(' - ').str[0]
        df_merged = pickle.merge(
            df,
            on=['player_name'],
            suffixes=('_movement', '_43to7')
        )
        # st.write(df_merged)
        player_name_compare = st.selectbox(
            "Search for a Comparison Player",
            # options=df['player_name'],
            options=df_merged['player_team'],
            index=None,
            placeholder="Type a Player Name"
        )
        if player_name_compare:
            # compare_players(player_name, player_name_compare)
            compare_players(player_name, player_name_compare, filename='top5_2526', expander=False)