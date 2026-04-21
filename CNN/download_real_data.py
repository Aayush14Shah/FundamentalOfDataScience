import os
import numpy as np
import rasterio
from dotenv import load_dotenv
from sentinelhub import (
    SHConfig,
    SentinelHubRequest,
    MimeType,
    CRS,
    BBox,
    DataCollection,
    bbox_to_dimensions
)

# Load credentials
load_dotenv()

def get_env_var(var_name):
    val = os.getenv(var_name)
    if val:
        # Strip potential quotes and whitespace
        return val.strip().strip('"').strip("'")
    return None

CLIENT_ID = get_env_var("CDSE_CLIENT_ID")
CLIENT_SECRET = get_env_var("CDSE_CLIENT_SECRET")

def setup_config():
    if not CLIENT_ID or not CLIENT_SECRET or "your_client_id" in CLIENT_ID:
        print(f"DEBUG: CLIENT_ID present: {bool(CLIENT_ID)}")
        print(f"DEBUG: CLIENT_SECRET present: {bool(CLIENT_SECRET)}")
        raise ValueError("Please set CDSE_CLIENT_ID and CDSE_CLIENT_SECRET in your .env file.")
    
    config = SHConfig()
    config.sh_client_id = CLIENT_ID
    config.sh_client_secret = CLIENT_SECRET
    config.sh_token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    config.sh_base_url = "https://sh.dataspace.copernicus.eu"
    
    # Debug: verify URLs
    print(f"DEBUG: Using Base URL: {config.sh_base_url}")
    print(f"DEBUG: Using Token URL: {config.sh_token_url}")
    
    return config

def download_hotspot_data(name, lat, lon, output_path):
    config = setup_config()
    
    # Define a ~10km bounding box around the hotspot
    bbox = BBox(bbox=[lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05], crs=CRS.WGS84)
    resolution = 10 # 10 meters per pixel for Sentinel-2
    size = bbox_to_dimensions(bbox, resolution=resolution)

    # Force the DataCollection to use CDSE endpoint
    # This is often needed to override the default sentinel-hub.com URL
    data_collection = DataCollection.SENTINEL2_L2A.define_from(
        "CDSE_S2L2A",
        service_url=config.sh_base_url
    )

    # Evalscript to return True Color
    evalscript = """
    //VERSION=3
    function setup() {
        return {
            input: ["B04", "B03", "B02"],
            output: { bands: 3, sampleType: "FLOAT32" }
        };
    }
    function evaluatePixel(sample) {
        return [sample.B04 / 10000, sample.B03 / 10000, sample.B02 / 10000];
    }
    """

    print(f"Searching for data for {name}...")
    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=data_collection,
                time_interval=('2023-10-01', '2024-03-31'),
                maxcc=0.1
            )
        ],
        responses=[SentinelHubRequest.output_response('default', MimeType.TIFF)],
        bbox=bbox,
        size=size,
        config=config
    )

    print(f"Attempting download from CDSE...")
    data = request.get_data()
    
    if not data:
        print("No data found for the selected criteria.")
        return

    # SentinelHubRequest returns a list of arrays. We want the first one.
    image = data[0] # Shape: (H, W, 3)

    # Save using rasterio to keep metadata if possible, 
    # though here we are manually constructing the file.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # We'll save it as a standard GeoTIFF
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=image.shape[0],
        width=image.shape[1],
        count=3,
        dtype='float32',
        crs='EPSG:4326',
        transform=rasterio.transform.from_bounds(*bbox, image.shape[1], image.shape[0])
    ) as dst:
        for i in range(3):
            dst.write(image[:, :, i], i + 1)

    print(f"Successfully saved real data to: {output_path}")

if __name__ == "__main__":
    # Available hotspots from your project
    HOTSPOTS = {
        "Strait of Hormuz": (26.5667, 56.2500),
        "South China Sea": (9.8000, 114.2000),
        "Strait of Taiwan": (24.5000, 120.5000),
        "Ukraine Border": (48.0000, 38.5000),
        "Red Sea": (12.5833, 43.4167),
        "Korean DMZ": (38.3114, 127.1432),
    }

    # CHANGE THIS to the hotspot you want to download
    SELECTED_KEY = "Strait of Taiwan" 

    if SELECTED_KEY in HOTSPOTS:
        lat, lon = HOTSPOTS[SELECTED_KEY]
        # Generate the filename the same way app.py does
        safe_name = SELECTED_KEY.replace(' ', '_').replace('(','').replace(')','').replace('/','_')
        
        try:
            download_hotspot_data(
                SELECTED_KEY, 
                lat, lon, 
                f"mock_data/{safe_name}.tif"
            )
        except Exception as e:
            print(f"Error: {e}")
            print("\nTIP: Make sure you created an OAuth Client at:")
            print("https://dataspace.copernicus.eu/dashboard/oauth-clients")
    else:
        print(f"Hotspot '{SELECTED_KEY}' not found in the list.")
