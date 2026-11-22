from PIL import Image
from PIL.ExifTags import TAGS
import os

def extract_metadata(image_path: str) -> dict:
    """
    Extracts basic EXIF and checks for C2PA metadata.
    """
    metadata = {}
    try:
        image = Image.open(image_path)
        exifdata = image.getexif()
        
        exif_dict = {}
        if exifdata is not None:
            for tag_id in exifdata:
                tag = TAGS.get(tag_id, tag_id)
                data = exifdata.get(tag_id)
                if isinstance(data, bytes):
                    data = data.decode(errors="replace")
                exif_dict[str(tag)] = str(data)
                
        metadata['exif'] = exif_dict
        
        # Simple simulated C2PA check
        # In a real app, you would use c2patool or a dedicated library
        metadata['c2pa'] = {
            'has_c2pa_manifest': False,
            'signer': None,
            'software_agent': exif_dict.get('Software', 'Unknown')
        }
        
    except Exception as e:
        metadata['error'] = str(e)
        
    return metadata
