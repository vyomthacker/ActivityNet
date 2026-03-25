# import json

# annotations = json.load(open("train.json"))
# train_ids = json.load(open("train_ids.json"))

# print("Total annotated videos:", len(annotations))
# print("Train split videos:", len(train_ids))

# print(type(train_ids))
# print(train_ids[:5])

# filtered_data = {}

# missing_annotation = 0

# for vid in train_ids:
#     if vid in annotations:
#         filtered_data[vid] = annotations[vid]
#     else:
#         missing_annotation += 1

# print("Filtered videos:", len(filtered_data))
# print("Missing annotations:", missing_annotation)

# import os

# VIDEO_DIR = "videos"

# samples = []

# missing_video = 0

# for vid in train_ids:
#     if vid not in annotations:
#         continue

#     info = annotations[vid]
#     yt_id = vid[2:]
#     video_path = os.path.join(VIDEO_DIR, yt_id + ".mp4")

#     if not os.path.exists(video_path):
#         missing_video += 1
#         continue

#     for ts, sent in zip(info["timestamps"], info["sentences"]):
#         samples.append({
#             "video_path": video_path,
#             "query": sent.strip(),
#             "start": ts[0],
#             "end": ts[1]
#         })

# print("Final samples:", len(samples))
# print("Missing videos:", missing_video)

# for i in range(1):
#     s = samples[i]
#     print(s["video_path"])
#     print(s["query"])
#     print(s["start"], s["end"])
#     print("------")


import json
import os

data = json.load(open("train.json"))

VIDEO_DIR = "videos"

samples = []

for vid, info in data.items():
    yt_id = vid[2:]  # remove "v_"
    video_path = os.path.join(VIDEO_DIR, yt_id + ".mp4")

    if not os.path.exists(video_path):
        continue  # skip missing videos

    for ts, sent in zip(info["timestamps"], info["sentences"]):
        samples.append({
            "video_path": video_path,
            "query": sent.strip(),
            "start": ts[0],
            "end": ts[1],
            "duration": info["duration"]
        })

print("Total usable samples:", len(samples))