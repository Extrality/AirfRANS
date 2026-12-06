from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

base = Path("../../resultados/evaluacion_airfrans/full/COMPARACION_ARTICULO")
mis = base / "MIS_RESULTADOS"
art = base / "ARTICULO"
out = base / "COMPARADAS"
out.mkdir(parents=True, exist_ok=True)

pares = [
    ("articulo_superficie_0.png", "superficie_caso_0.png", "comparacion_superficie_caso_0.png"),
    ("articulo_capa_limite_0.png", "capa_limite_caso_0.png", "comparacion_capa_limite_caso_0.png"),
    ("articulo_malla.png", None, "comparacion_malla.png"),
    ("articulo_campos.png", None, "comparacion_campos.png"),
]

def buscar_patron(carpeta, prefijo):
    candidatos = sorted(carpeta.glob(f"{prefijo}*.png"))
    return candidatos[0] if candidatos else None

for art_name, my_name, out_name in pares:
    art_path = art / art_name

    if my_name is None:
        if "malla" in out_name:
            my_path = buscar_patron(mis, "malla_")
        elif "campos" in out_name:
            my_path = buscar_patron(mis, "campos_")
        else:
            my_path = None
    else:
        my_path = mis / my_name

    if not art_path.exists():
        print(f"[FALTA ARTICULO] {art_path.name}")
        continue

    if my_path is None or not my_path.exists():
        print(f"[FALTA RESULTADO] {my_path}")
        continue

    img1 = Image.open(art_path).convert("RGB")
    img2 = Image.open(my_path).convert("RGB")

    max_h = max(img1.height, img2.height)

    def redimensionar(img, target_h):
        if img.height == target_h:
            return img
        new_w = int(img.width * target_h / img.height)
        return img.resize((new_w, target_h))

    img1 = redimensionar(img1, max_h)
    img2 = redimensionar(img2, max_h)

    margen = 30
    titulo_h = 60
    ancho_total = img1.width + img2.width + margen * 3
    alto_total = max_h + titulo_h + margen * 2

    canvas = Image.new("RGB", (ancho_total, alto_total), "white")
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except:
        font = ImageFont.load_default()

    draw.text((margen + 20, 15), "Articulo", fill="black", font=font)
    draw.text((margen*2 + img1.width + 20, 15), "Mi resultado", fill="black", font=font)

    canvas.paste(img1, (margen, titulo_h))
    canvas.paste(img2, (margen*2 + img1.width, titulo_h))

    save_path = out / out_name
    canvas.save(save_path)
    print(f"[OK] {save_path}")
