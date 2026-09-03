import csv

def txt_to_csv(txt_path: str, csv_path: str):
    with open(file=csv_path, mode='w', encoding='utf-8', newline='') as csvf:
        csv_writer = csv.writer(csvf)
        csv_writer.writerow(['File Name', 'Cloud Percentage', 'Outside ROI Percentage', 'NDVI Min', 'NDVI Max', 'MNDWI Min', 'MNDWI Max'])
        with open(file=txt_path, mode='r', encoding='utf-8') as f:
            for line in f:
                elem = line.split()
                file_name, cloud_pct, outside_roi_pct, ndvi_min, ndvi_max, mndwi_min, mndwi_max = \
                elem[2], elem[4], elem[5], elem[6], elem[7], elem[8], elem[9]
                csv_writer.writerow([file_name, float(cloud_pct[6:-1]), float(outside_roi_pct[12:-1]), 
                                    float(ndvi_min[6:-1]), float(ndvi_max[:-1]), float(mndwi_min[7:-1]), float(mndwi_max[:-1])])


def main():
    PATH_TO_TXT = "../../hanoi_assets/sentinel2_bands_logs.txt"
    PATH_TO_CSV = "../../hanoi_assets/sentinel2_bands_logs.csv"
    txt_to_csv(txt_path=PATH_TO_TXT, csv_path=PATH_TO_CSV)

if __name__ == "__main__":
    main()