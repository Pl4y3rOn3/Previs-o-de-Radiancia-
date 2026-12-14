import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
import contextily.tile as ctx_tile

# Define um User-Agent próprio para evitar o bloqueio 403 do OpenStreetMap
ctx_tile.USER_AGENT = "PesquisaAcademica_UFRPE_SolarIrradiance/1.0"

# 1. Carregar as coordenadas das 149 estações
df = pd.read_csv("coordenadas_estacoes_ne.csv", sep=";")

# Converter para GeoDataFrame (WGS84 -> Web Mercator EPSG:3857)
gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
    crs="EPSG:4326"
).to_crs(epsg=3857)

dev = gdf[gdf["split"] == "DEV"]
blind = gdf[gdf["split"] == "BLIND_TEST"]

# 2. Carregar limites estaduais diretamente via GeoJSON
url_estados = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/brazil-states.geojson"
estados = gpd.read_file(url_estados)
ufs_ne = ["MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"]
estados_ne = estados[estados["sigla"].isin(ufs_ne)].to_crs(epsg=3857)

# 3. Criar a figura
fig, ax = plt.subplots(figsize=(10, 9), dpi=300)

# Plotar limites estaduais
estados_ne.boundary.plot(ax=ax, edgecolor="#5c5c5c", linewidth=0.9, alpha=0.75, zorder=2)

# Plotar estações DEV e BLIND_TEST
dev.plot(
    ax=ax, color="#1f77b4", edgecolor="white", linewidth=0.8,
    markersize=65, alpha=0.92, label=f"Development Set — DEV (n = {len(dev)})", zorder=4
)

blind.plot(
    ax=ax, color="#d62728", edgecolor="black", linewidth=0.8,
    marker="^", markersize=95, alpha=0.95, label=f"Blind Test Set — BLIND_TEST (n = {len(blind)})", zorder=5
)

# Ajustar limites do mapa
xmin, ymin, xmax, ymax = gdf.total_bounds
pad_x = (xmax - xmin) * 0.08
pad_y = (ymax - ymin) * 0.06
ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

# 4. Adicionar fundo OpenStreetMap com zoom=7
# Caso o servidor Mapnik ainda dê 403 pelo bloqueio anterior, troque pela linha comentada abaixo (HOT):
ctx.add_basemap(
    ax,
    source=ctx.providers.OpenStreetMap.Mapnik,
    # source=ctx.providers.OpenStreetMap.HOT,
    zoom=7,
    attribution=""
)

# Anotação para a estação insular A302 (São Pedro e São Paulo)
a302 = gdf[gdf["codigo_estacao"] == "A302"]
if not a302.empty:
    pt = a302.geometry.iloc[0]
    ax.annotate(
        "A302 (São Pedro e São Paulo)",
        xy=(pt.x, pt.y),
        xytext=(pt.x - 650000, pt.y - 160000),
        fontsize=9, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1),
        zorder=6
    )

# 5. Estética final
ax.set_title(
    "Spatial Distribution of INMET Stations in Northeast Brazil\n(80/20 State-Stratified Hold-Out Split)",
    fontsize=13, fontweight="bold", pad=12
)
ax.set_axis_off()
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#bbbbbb", fontsize=10)

plt.tight_layout()
plt.savefig("fig1_mapa_estacoes_ne_osm.png", dpi=300, bbox_inches="tight")
print("Mapa salvo com sucesso em 'fig1_mapa_estacoes_ne_osm.png'!")