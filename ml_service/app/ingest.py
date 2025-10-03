"""
Ingest COCO (lmms-lab/COCO-Caption2017) into ChromaDB.
- Loads ONLY NUM_SAMPLES rows (no full dataset download).
- Saves images to IMAGE_VOLUME_PATH (/data/images).
- Stores image embeddings and caption embeddings in Chroma (two docs per image).
- Uses SentenceTransformer CLIP model (clip-ViT-B-32) for cross-modal embeddings.
"""

import os
import traceback
import requests
from io import BytesIO

import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from PIL import Image

# --- Configuration (env overrides allowed) ---
CHROMA_HOST = os.getenv("CHROMA_HOST", "vector_db")
CHROMA_PORT = os.getenv("CHROMA_PORT", "8000")

IMAGE_VOLUME_PATH = os.getenv("IMAGE_VOLUME_PATH", "/data/images")
MODEL_NAME = os.getenv("MODEL_NAME", "clip-ViT-B-32")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "multi_modal_collection")

DATASET_NAME = os.getenv("DATASET_NAME", "lmms-lab/COCO-Caption2017")
# For quick testing only — change or remove this later for full ingestion
NUM_SAMPLES = int(os.getenv("NUM_SAMPLES", "50"))

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
# --------------------------

def _save_image_field(item_image, dst_path):
    """
    Save various possible image representations to disk.
    item_image: could be PIL.Image, bytes, dict with 'bytes'/'path', or a URL string.
    Returns True if saved, False otherwise.
    """
    try:
        if item_image is None:
            return False

        # If it's already a PIL Image
        if hasattr(item_image, "save"):
            pil = item_image.convert("RGB")
            pil.save(dst_path, format="JPEG", quality=90)
            return True

        # If dataset supplies a dict with 'bytes' or 'path'
        if isinstance(item_image, dict):
            if "bytes" in item_image and item_image["bytes"] is not None:
                pil = Image.open(BytesIO(item_image["bytes"])).convert("RGB")
                pil.save(dst_path, format="JPEG", quality=90)
                return True
            if "path" in item_image and item_image["path"]:
                # local path within dataset cache
                src = item_image["path"]
                if os.path.exists(src):
                    Image.open(src).convert("RGB").save(dst_path, format="JPEG", quality=90)
                    return True

        # If it's raw bytes
        if isinstance(item_image, (bytes, bytearray)):
            pil = Image.open(BytesIO(item_image)).convert("RGB")
            pil.save(dst_path, format="JPEG", quality=90)
            return True

        # If it's a string, maybe a URL
        if isinstance(item_image, str) and item_image.startswith("http"):
            resp = requests.get(item_image, timeout=10)
            resp.raise_for_status()
            pil = Image.open(BytesIO(resp.content)).convert("RGB")
            pil.save(dst_path, format="JPEG", quality=90)
            return True

    except Exception as e:
        print("Exception saving image:", e)
        traceback.print_exc()

    return False

def _get_caption_list(item):
    """
    Normalize caption field(s) into a list of strings.
    Handles fields: 'caption', 'captions', 'text', 'sentence'
    """
    for k in ("caption", "captions", "text", "sentence", "sentences"):
        if k in item and item[k] is not None:
            val = item[k]
            if isinstance(val, str):
                return [val]
            if isinstance(val, (list, tuple)):
                # sometimes it's a list of dicts or strings; extract strings
                captions = []
                for v in val:
                    if isinstance(v, str):
                        captions.append(v)
                    elif isinstance(v, dict) and "text" in v:
                        captions.append(v["text"])
                if captions:
                    return captions
    return []

def run_ingestion():
    """
    Main function — intended to be called as a background task from your FastAPI app.
    """
    try:
        print("--- Background Task: Starting data ingestion process ---")

        # 1. Connect to Chroma
        print(f"Connecting to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}...")
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        print("Successfully connected to ChromaDB.")

        # 2. If there's data already, skip (preserves previous behavior)
        current_count = collection.count()
        if current_count > 0:
            print(f"Collection '{COLLECTION_NAME}' already contains {current_count} items. Skipping ingestion.")
            return

        # 3. Load embedding model
        print(f"Loading embedding model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully.")

        # 4. OPTIMIZED: Load dataset - only download NUM_SAMPLES rows
        print(f"Loading dataset '{DATASET_NAME}' (ONLY first {NUM_SAMPLES} rows - streaming mode)...")
        dataset = None
        
        # Try different split names with streaming to avoid downloading everything
        split_attempts = [
            ("train", f"train[:{NUM_SAMPLES}]"),
            ("validation", f"validation[:{NUM_SAMPLES}]"),
            ("val", f"val[:{NUM_SAMPLES}]"),
            ("test", f"test[:{NUM_SAMPLES}]"),
        ]
        
        for split_name, split_syntax in split_attempts:
            try:
                print(f"  Attempting to load '{split_syntax}'...")
                dataset = load_dataset(
                    DATASET_NAME, 
                    split=split_syntax,
                    streaming=False  # We use slice syntax instead
                )
                print(f"  ✓ Successfully loaded {len(dataset)} samples from '{split_name}' split")
                break
            except Exception as e:
                print(f"  ✗ Failed to load '{split_syntax}': {str(e)[:100]}")
                continue
        
        # If slicing didn't work, try streaming mode as last resort
        if dataset is None:
            print("  All slice attempts failed. Trying streaming mode...")
            try:
                # Load with streaming, then take only NUM_SAMPLES
                ds_stream = load_dataset(DATASET_NAME, streaming=True)
                
                # Find first available split
                available_splits = list(ds_stream.keys()) if isinstance(ds_stream, dict) else []
                print(f"  Available splits: {available_splits}")
                
                if available_splits:
                    split_to_use = available_splits[0]
                    print(f"  Using split: '{split_to_use}'")
                    
                    # Take only NUM_SAMPLES from stream
                    from itertools import islice
                    items = list(islice(ds_stream[split_to_use], NUM_SAMPLES))
                    
                    # Convert to dataset-like structure
                    from datasets import Dataset
                    dataset = Dataset.from_list(items)
                    print(f"  ✓ Successfully loaded {len(dataset)} samples via streaming")
                    
            except Exception as e_stream:
                print(f"  ✗ Streaming mode also failed: {e_stream}")
                raise RuntimeError("Could not load dataset with any method. Aborting ingestion.") from e_stream

        if dataset is None or len(dataset) == 0:
            raise RuntimeError("Dataset loaded is empty. Aborting ingestion.")

        # DIAGNOSTIC: Show dataset structure
        print(f"\n=== Dataset Info ===")
        print(f"Total samples to process: {len(dataset)}")
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"Sample keys: {sample.keys() if isinstance(sample, dict) else 'Not a dict'}")
            if isinstance(sample, dict):
                for k in ("id", "image_id", "imageID", "img_id", "image", "caption", "captions"):
                    if k in sample:
                        val = sample[k]
                        if isinstance(val, (str, int, float)):
                            print(f"  {k}: {val}")
                        else:
                            print(f"  {k}: <{type(val).__name__}>")
        print("===================\n")

        # Ensure image folder exists
        os.makedirs(IMAGE_VOLUME_PATH, exist_ok=True)

        total_items = len(dataset)
        print(f"Starting to process {total_items} items in batches of {BATCH_SIZE}...")

        # We'll process in batches and add to Chroma
        for i in range(0, total_items, BATCH_SIZE):
            batch_indices = list(range(i, min(i + BATCH_SIZE, total_items)))
            try:
                batch = dataset.select(batch_indices)
            except Exception:
                # Some datasets are plain lists; fallback
                batch = [dataset[j] for j in batch_indices]

            ids_to_add = []
            docs_to_add = []
            metadatas_to_add = []
            embeddings_to_add = []

            # We will compute embeddings for captions and images per batch
            caption_texts_for_batch = []
            caption_id_map = []  # map idx -> (caption_id, metadata)
            image_objects_for_batch = []
            image_id_map = []     # map idx -> (image_id, metadata)

            for item_idx, item in enumerate(batch):
                global_idx = i + item_idx
                
                # Determine a stable image id with better fallback logic
                image_identifier = None
                if isinstance(item, dict):
                    # try a few keys for id
                    for k in ("image_id", "imageID", "img_id"):
                        if k in item and item[k] is not None:
                            # Convert to string and validate it's not empty or invalid
                            candidate = str(item[k]).strip()
                            if candidate and candidate != "-1" and candidate.lower() != "none":
                                image_identifier = candidate
                                break
                
                # Always fall back to global index if no valid ID found
                if not image_identifier:
                    image_identifier = f"coco_idx_{global_idx}"
                    # Only print warning occasionally to avoid spam
                    if global_idx < 3 or global_idx % 10 == 0:
                        print(f"  Note: Using fallback ID for item {global_idx}: {image_identifier}")

                # Save image to volume
                img_filename = f"{image_identifier}.jpg"
                img_path = os.path.join(IMAGE_VOLUME_PATH, img_filename)

                saved = False
                # Try different field names for image
                img_field = None
                if isinstance(item, dict):
                    for k in ("image", "img", "image_data"):
                        if k in item:
                            img_field = item[k]
                            break

                if img_field is not None:
                    saved = _save_image_field(img_field, img_path)

                # If not saved and there is an 'image_url' field, try that
                if (not saved) and isinstance(item, dict):
                    for url_key in ("image_url", "img_url", "url"):
                        if url_key in item and item[url_key]:
                            saved = _save_image_field(item[url_key], img_path)
                            if saved:
                                break

                if not saved:
                    if global_idx < 3:  # Only print first few warnings
                        print(f"  Warning: Could not save image for item {global_idx} (id={image_identifier})")
                    img_path = None

                # Collect image for embedding if saved
                if img_path and os.path.exists(img_path):
                    try:
                        pil = Image.open(img_path).convert("RGB")
                        image_objects_for_batch.append(pil)
                        image_id_map.append((image_identifier, {"image_path": img_path, "image_id": image_identifier, "type": "image"}))
                    except Exception as e:
                        print(f"  Warning: Failed to open image at {img_path}: {e}")

                # Collect captions
                caption_list = _get_caption_list(item)
                if not caption_list:
                    continue

                for cap_idx, cap_text in enumerate(caption_list):
                    cap_id = f"{image_identifier}_cap_{cap_idx}"
                    caption_texts_for_batch.append(cap_text)
                    caption_id_map.append((cap_id, {"image_path": img_path, "image_id": image_identifier, "type": "caption", "caption_index": cap_idx}))

            # Compute caption embeddings (if any)
            if caption_texts_for_batch:
                try:
                    cap_embs = model.encode(caption_texts_for_batch, convert_to_numpy=True)
                except Exception:
                    cap_embs = model.encode(caption_texts_for_batch)
                
                for idx_cap, emb in enumerate(cap_embs):
                    cap_id, cap_meta = caption_id_map[idx_cap]
                    ids_to_add.append(cap_id)
                    docs_to_add.append(caption_texts_for_batch[idx_cap])
                    metadatas_to_add.append(cap_meta)
                    embeddings_to_add.append(emb.tolist() if hasattr(emb, "tolist") else list(emb))

            # Compute image embeddings (if any)
            if image_objects_for_batch:
                try:
                    img_embs = model.encode(image_objects_for_batch, convert_to_numpy=True)
                except Exception:
                    img_embs = model.encode(image_objects_for_batch)
                
                for idx_img, emb in enumerate(img_embs):
                    image_identifier, image_meta = image_id_map[idx_img]
                    img_doc_id = f"{image_identifier}_img"
                    ids_to_add.append(img_doc_id)
                    docs_to_add.append("[IMAGE EMBEDDING]")
                    metadatas_to_add.append(image_meta)
                    embeddings_to_add.append(emb.tolist() if hasattr(emb, "tolist") else list(emb))

            # Verify uniqueness and add to Chroma
            if embeddings_to_add:
                unique_ids = set(ids_to_add)
                if len(unique_ids) != len(ids_to_add):
                    print(f"  ERROR: Found {len(ids_to_add) - len(unique_ids)} duplicate IDs in batch {i//BATCH_SIZE + 1}")
                    from collections import Counter
                    id_counts = Counter(ids_to_add)
                    duplicates = [id_ for id_, count in id_counts.items() if count > 1]
                    print(f"  Duplicate IDs: {duplicates[:5]}...")  # Show first 5
                    print("  Skipping this batch!")
                    continue
                
                try:
                    collection.add(
                        embeddings=embeddings_to_add,
                        documents=docs_to_add,
                        metadatas=metadatas_to_add,
                        ids=ids_to_add
                    )
                except Exception as e:
                    print(f"  Error adding to Chroma for batch {i//BATCH_SIZE + 1}: {e}")
                    traceback.print_exc()
                    continue

            current_count = collection.count()
            print(f"✓ Batch {i//BATCH_SIZE + 1}/{(total_items + BATCH_SIZE - 1)//BATCH_SIZE} complete. Added {len(ids_to_add)} items. Total in DB: {current_count}")

        final_count = collection.count()
        print(f"\n{'='*60}")
        print(f"✓ Data ingestion complete!")
        print(f"  Total documents in collection: {final_count}")
        print(f"  Expected: ~{total_items * 2} (captions + images)")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ Fatal error during ingestion: {e}")
        print(f"{'='*60}\n")
        traceback.print_exc()