import numpy as np, csv
from PIL import Image, ImageDraw
rng = np.random.default_rng(20)
clusters = [("North Hub", 77.2, 28.6, 1.2, 90), ("West Hub", 72.85, 19.1, 0.8, 70), ("South Hub", 77.6, 12.97, 0.7, 60),
            ("East Hub", 88.36, 22.57, 0.8, 40), ("Central Hub", 79.0, 23.2, 3.0, 40)]
rows = []
for name, lon, lat, s, n in clusters:
    for i in range(n):
        rows.append([round(lat + rng.normal(0, s * 0.7), 5), round(lon + rng.normal(0, s), 5), name, "SYNTHETIC point %d" % (len(rows) + 1)])
with open("smoke_test/smoke_points.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lat", "lon", "category", "name", "note"])
    for r in rows:
        w.writerow(r + ["SYNTHETIC smoke-test data, not real"])
print(len(rows))
S = 600
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.ellipse([90, 120, 510, 560], fill=(150, 160, 185, 255), outline=(30, 34, 50, 255), width=10)
d.ellipse([170, 40, 430, 300], fill=(120, 130, 160, 255), outline=(30, 34, 50, 255), width=10)
for ex in (250, 350):
    d.ellipse([ex - 28, 140, ex + 28, 196], fill=(255, 140, 30, 255))
    d.ellipse([ex - 12, 156, ex + 12, 180], fill=(10, 10, 10, 255))
d.polygon([(285, 200), (315, 200), (300, 240)], fill=(40, 40, 50, 255))
img.save("smoke_test/mascot/smoke_mascot_placeholder.png")
