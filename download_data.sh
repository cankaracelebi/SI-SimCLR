#!/usr/bin/env bash
# Crops and annotations from Zenodo (doi:10.5281/zenodo.19553134) into data/.
set -euo pipefail
cd "$(dirname "$0")"
URL=https://zenodo.org/records/19553134/files
mkdir -p data
curl -L --fail -o data/processed_crops.zip "$URL/processed_crops.zip?download=1"
curl -L --fail -o data/annotations_processed_crops_zenodo_original.csv "$URL/annotations_processed_crops.csv?download=1"
rm -rf data/_unzip
unzip -q data/processed_crops.zip -x '__MACOSX/*' -d data/_unzip
mkdir -p data/processed_crops
mv data/_unzip/images/images data/processed_crops/images
rm -rf data/_unzip data/processed_crops.zip
python - <<'EOF'
import pandas as pd
a = pd.read_csv("data/annotations_processed_crops_zenodo_original.csv")
a = a.rename(columns={"img_id": "img_code", "well_row": "row", "well_col": "col", "well_id": "well"})
a.to_csv("data/annotations_processed_crops.csv", index=False)
# The lab's annotation file (crop16_EF_2405.csv): same rows, batch-prefixed plates, lab cell-line names, local paths.
lab_names = {"MUT1": "GLIA", "MUT2": "GLIB", "MUT3": "CBID", "MUT4": "CBIE", "MUT5": "CBI", "CTRL3": "CTRL5"}
c = a.copy()
c["file_name"] = c["img_code"].str.replace(r"\.tif$", "", regex=True)
c["plate"] = c["experiment"] + "_" + c["plate"]
c["cell_line"] = c["cell_line"].replace(lab_names)
c["path"] = "data/processed_crops/images/" + c["img_code"]
c["img_code"] = c["path"]
cols = ["file_name", "experiment", "plate", "condition", "cell_line", "als_label", "row", "col", "number_of_fov", "fov",
        "well", "crop", "path", "B_entropy_intensity", "G_entropy_intensity", "mutation", "img_code", "mut_cond"]
c[cols].to_csv("data/crop16_EF_2405.csv", index=False)
EOF
echo "$(ls data/processed_crops/images | wc -l) crops in data/processed_crops/images"
