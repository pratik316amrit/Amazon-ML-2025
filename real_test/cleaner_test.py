import pandas as pd
import re

# -------------------------
# Helper Functions
# -------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.replace("â€™", "'").replace("\n", " ").replace('"', '')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_brand(item_name):
    if not isinstance(item_name, str) or not item_name:
        return "NA"
    
    item_name = item_name.strip()
    if item_name and item_name[0].islower():
        words = item_name.split()
        words[0] = words[0].capitalize()
        item_name = " ".join(words)
    
    descriptive_words = {
        'assorted', 'variety', 'pack', 'organic', 'natural', 'premium', 'original',
        'classic', 'fresh', 'pure', 'extra', 'whole', 'dried', 'canned', 'frozen',
        'instant', 'quick', 'easy', 'gourmet', 'deluxe', 'select', 'special',
        'traditional', 'authentic', 'homestyle', 'family', 'mini', 'large', 'small',
        'medium', 'jumbo', 'super', 'ultra', 'plus', 'max', 'light', 'lite', 'fat',
        'free', 'sugar', 'sodium', 'gluten', 'dairy', 'unsweetened', 'sweetened',
        'salted', 'unsalted', 'roasted', 'raw', 'cooked', 'baked', 'fried',
        'grilled', 'smoked', 'cured', 'aged'
    }
    
    words = item_name.split()
    brand_words = []
    for i, w in enumerate(words):
        if re.search(r'\d', w): break
        if i > 0 and w.lower() in descriptive_words: break
        if i > 0 and w.islower(): break
        brand_words.append(w.strip(",.-"))
        if len(brand_words) >= 3: break
    
    return " ".join(brand_words) if brand_words else "NA"

def normalize_unit(value, unit):
    if value in ['NA', None] or unit in ['NA', None, '']: return 'NA'
    try: value = float(value)
    except: return 'NA'
    unit = unit.lower().strip()
    conversions = {
        'ounce': 28.35, 'oz': 28.35, 'fl oz': 29.57, 'fluid ounce': 29.57,
        'ml': 1.0, 'milliliter': 1.0, 'g': 1.0, 'gram': 1.0,
        'lb': 453.592, 'pound': 453.592, 'kg': 1000.0, 'count': 1.0
    }
    for k, factor in conversions.items():
        if k in unit: return value * factor
    return value

def extract_features(text):
    features = {}
    text = str(text) if text else ""

    # Item Name
    name_match = re.search(r'Item Name:\s*([^\n]+?)(?=\n|Bullet|Value:|Product Description:|$)', text, re.IGNORECASE | re.DOTALL)
    item_name = name_match.group(1).strip(' "\'') if name_match else 'NA'
    features['item_name'] = item_name

    # Brand
    features['brand'] = extract_brand(item_name)

    # Pack Quantity
    pack_match = re.search(r'[(\[]?pack of (\d+)[)\]]?', item_name, re.IGNORECASE)
    features['pack_qty'] = int(pack_match.group(1)) if pack_match else 1

    # Value
    val_match = re.search(r'Value:\s*([\d.]+)', text, re.IGNORECASE)
    features['value_num'] = float(val_match.group(1)) if val_match else 'NA'

    unit_match = re.search(r'Unit:\s*([^\n]+)', text, re.IGNORECASE)
    features['value_unit'] = unit_match.group(1).strip().lower() if unit_match else 'NA'

    # Weight/volume from item name
    size_patterns = [r'(\d+(?:\.\d+)?)\s*(ounce|oz|fl oz|fluid ounce|count|ml|milliliter|g|gram|lb|pound|kg)s?\b',
                     r'(\d+(?:\.\d+)?)\s*-?\s*(oz|ml|g|lb)']
    size_match = next((re.search(p, item_name, re.IGNORECASE) for p in size_patterns if re.search(p, item_name, re.IGNORECASE)), None)
    if size_match:
        features['weight_val'] = float(size_match.group(1))
        features['weight_unit'] = size_match.group(2).lower()
    else:
        features['weight_val'] = 'NA'
        features['weight_unit'] = 'NA'

    # Normalized weight/value
    features['normalized_weight'] = normalize_unit(features['weight_val'], features['weight_unit'])
    features['normalized_value'] = normalize_unit(features['value_num'], features['value_unit'])

    # Total weight
    features['total_weight'] = float(features['normalized_weight']) * features['pack_qty'] if features['normalized_weight'] != 'NA' else 'NA'

    # Price per unit placeholder
    features['price_per_unit'] = 'NA'

    # Clean text
    text_parts = [features['brand'], features['item_name']]
    if features['pack_qty'] > 1: text_parts.append(f"pack of {features['pack_qty']}")
    if features['weight_val'] != 'NA': text_parts.append(f"{features['weight_val']} {features['weight_unit']}")
    if features['value_num'] != 'NA': text_parts.append(f"{features['value_num']} {features['value_unit']}")
    features['clean_text'] = ' '.join([str(p) for p in text_parts if p])

    return features

# -------------------------
# CSV Processing
# -------------------------
def process_csv(input_file, output_file, num_rows=None, chunk_size=10000):
    total_rows = sum(1 for _ in open(input_file)) - 1
    print(f"Total rows: {total_rows:,}")
    if num_rows: total_rows = min(total_rows, num_rows)

    first_chunk = True
    chunks_processed = 0
    for chunk in pd.read_csv(input_file, chunksize=chunk_size, nrows=num_rows):
        print(f"Processing rows {chunks_processed*chunk_size+1:,} to {chunks_processed*chunk_size+len(chunk):,}...")
        processed_chunk = pd.DataFrame(list(chunk['catalog_content'].apply(extract_features)))
        processed_chunk['sample_id'] = chunk['sample_id'].values
        processed_chunk['image_link'] = chunk['image_link'].values
        if 'price' in chunk.columns:
            processed_chunk['price'] = chunk['price'].values
            processed_chunk['price_per_unit'] = processed_chunk.apply(
                lambda r: float(r['price'])/float(r['normalized_value']) if r['normalized_value'] != 'NA' else 'NA', axis=1)
        else:
            processed_chunk['price'] = 'NA'
            processed_chunk['price_per_unit'] = 'NA'

        cols_order = [
            'sample_id', 'brand', 'item_name', 'pack_qty', 'weight_val', 'weight_unit',
            'normalized_weight', 'total_weight', 'value_num', 'value_unit',
            'normalized_value', 'price', 'price_per_unit', 'clean_text', 'image_link'
        ]
        processed_chunk = processed_chunk[cols_order]

        processed_chunk.to_csv(output_file, index=False, mode='w' if first_chunk else 'a', header=first_chunk)
        first_chunk = False
        chunks_processed += 1

    print(f" Processed data saved to {output_file}")
    return pd.read_csv(output_file)

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    INPUT_CSV = "test.csv"
    OUTPUT_CSV = "test_cleaned_full.csv"
    df_full = process_csv(INPUT_CSV, OUTPUT_CSV)
    print(" Processing complete!")
