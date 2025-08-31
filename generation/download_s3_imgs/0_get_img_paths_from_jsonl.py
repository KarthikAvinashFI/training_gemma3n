import json
# we will get a .txt file that indicates all the images that need to be downloaded from s3 for the mentioned .jsonl file

input_file = "/home/ubuntu/fi-slm/axo3/train_data_variations/explanation_assistant/fagi_train_toxicity_200.jsonl"     # JSONL file path
output_file = "image_paths_main.txt"

paths = []

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            for msg in data.get("messages", []):
                for content in msg.get("content", []):
                    if content.get("type") == "image":
                        img_path = content.get("path", "")
                        if img_path:
                            # Find the index of "image/" or "images/"
                            for key in ["image/", "images/"]:
                                idx = img_path.find(key)
                                if idx != -1:
                                    img_path = img_path[idx:]
                                    break
                            paths.append(img_path)
        except json.JSONDecodeError as e:
            print(f"Skipping invalid JSON line: {e}")

# Write unique paths (optional: remove duplicates)
with open(output_file, "w", encoding="utf-8") as f:
    for p in paths:
        f.write(p + "\n")

print(f"Extracted {len(paths)} image paths to {output_file}")
