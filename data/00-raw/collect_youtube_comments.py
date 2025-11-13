"""
collect_youtube_comments.py
- Collect videos for queries (2013-2024)
- Fetch video metadata (title, channel, publishedAt)
- Fetch top-level comments + replies
- Attach parent_text to replies
- Store into SQLite (videos, comments) and export Parquet/CSV tables

Dependencies:
pip install google-api-python-client pandas tqdm sqlalchemy pyarrow
"""

import re
import time
import math
from googleapiclient.discovery import build
import pandas as pd
from tqdm import tqdm
from sqlalchemy import create_engine
import sqlite3

# ----------------- USER CONFIG -----------------
API_KEY = "AIzaSyB8St1zGfBLzGpuJDiZnNuwqNdWLpKQaJE"  # <-- replace
QUERIES = ["soy protein", "soy protein isolate", "soy protein vs whey", "is soy protein bad for you", "soy protein myths", "soy testosterone"]
VIDEOS_PER_QUERY = 100
MAX_COMMENTS_PER_VIDEO = 500
YEARS = list(range(2013, 2025))
TARGET_PER_YEAR = 300
DB_PATH = "soy_youtube_comments.db"
PARQUET_DIR = "exports"
PAUSE_BETWEEN_VIDEO = 0.9
# ------------------------------------------------

youtube = build("youtube", "v3", developerKey=API_KEY)

def get_video_ids_and_meta(query, max_results=VIDEOS_PER_QUERY):
    """
    Returns list of dicts: {'video_id','title','channel_title','published_at'}
    """
    out = []
    per_page = 50
    pages = math.ceil(max_results / per_page)
    next_page_token = None
    fetched = 0
    for _ in range(pages):
        req = youtube.search().list(
            q=query, part="id,snippet", type="video", order="relevance",
            maxResults=min(per_page, max_results - fetched),
            publishedAfter="2013-01-01T00:00:00Z",
            publishedBefore="2024-12-31T23:59:59Z",
            pageToken=next_page_token
        )
        resp = req.execute()
        for item in resp.get("items", []):
            vid = item["id"]["videoId"]
            snip = item["snippet"]
            out.append({
                "video_id": vid,
                "title": snip.get("title"),
                "channel_title": snip.get("channelTitle"),
                "video_published_at": snip.get("publishedAt")
            })
            fetched += 1
        next_page_token = resp.get("nextPageToken")
        if not next_page_token:
            break
    return out

def get_comments_and_replies(video_id, max_comments=MAX_COMMENTS_PER_VIDEO):
    """
    Returns list of dicts per comment or reply with fields:
    comment_id, video_id, parent_id (None for top-level), text, raw_text, author, published_at, like_count
    """
    collected = []
    try:
        resp = youtube.commentThreads().list(
            part="snippet,replies", videoId=video_id, textFormat="plainText", maxResults=100
        ).execute()
    except Exception as e:
        print(f"[ERR] video {video_id}: {e}")
        return collected

    fetched = 0
    while resp:
        for item in resp.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            top_id = item["snippet"]["topLevelComment"]["id"]
            collected.append({
                "comment_id": top_id,
                "video_id": video_id,
                "parent_id": None,
                "raw_text": top.get("textDisplay", ""),
                "author": top.get("authorDisplayName"),
                "published_at": top.get("publishedAt"),
                "like_count": top.get("likeCount", 0)
            })
            fetched += 1

            replies = item.get("replies", {}).get("comments", [])
            for r in replies:
                r_snip = r["snippet"]
                collected.append({
                    "comment_id": r["id"],
                    "video_id": video_id,
                    "parent_id": top_id,
                    "raw_text": r_snip.get("textDisplay", ""),
                    "author": r_snip.get("authorDisplayName"),
                    "published_at": r_snip.get("publishedAt"),
                    "like_count": r_snip.get("likeCount", 0)
                })
                fetched += 1

            if fetched >= max_comments:
                break

        if fetched >= max_comments:
            break

        if "nextPageToken" in resp:
            try:
                resp = youtube.commentThreads().list(
                    part="snippet,replies", videoId=video_id, textFormat="plainText",
                    pageToken=resp["nextPageToken"], maxResults=100
                ).execute()
            except Exception as e:
                print(f"[ERR paging {video_id}]: {e}")
                break
        else:
            break

    return collected

def clean_text_keep_emoji(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ------------- Collect videos + comments -------------
videos_meta = []
comments_all = []
seen_comment_ids = set()

for q in QUERIES:
    print(f"\nSearching videos for query: '{q}'")
    vids = get_video_ids_and_meta(q)
    print(f"Found {len(vids)} videos (query: {q})")
    for v in tqdm(vids, desc=f"videos:{q}", unit="vid"):
        videos_meta.append(v)
        vid = v["video_id"]
        comments = get_comments_and_replies(vid)
        for c in comments:
            cid = c["comment_id"]
            if cid in seen_comment_ids:
                continue
            seen_comment_ids.add(cid)
            c["clean_text"] = clean_text_keep_emoji(c["raw_text"])
            try:
                c["year"] = pd.to_datetime(c.get("published_at")).year
            except Exception:
                c["year"] = None
            comments_all.append(c)
        time.sleep(PAUSE_BETWEEN_VIDEO)

print(f"\nCollected {len(videos_meta)} video rows and {len(comments_all)} unique comment rows.")

# ------------- Convert to DataFrames and attach parent_text -------------
df_videos = pd.DataFrame(videos_meta).drop_duplicates(subset=["video_id"])
df_comments = pd.DataFrame(comments_all)

# attach parent_text for replies by merging comments with themselves on parent_id -> comment_id
parent_map = df_comments[['comment_id', 'clean_text']].rename(columns={'comment_id':'parent_id', 'clean_text':'parent_text'})
df_comments = df_comments.merge(parent_map, how='left', on='parent_id')

# drop rows with no year, and empty texts
df_comments = df_comments.dropna(subset=['year'])
df_comments = df_comments[df_comments['clean_text'].str.strip() != ""]

# ------------- Year-stratified sampling of comments -------------
sample_frames = []
counts_by_year = {}
for y in YEARS:
    sub = df_comments[df_comments['year'] == y]
    counts_by_year[y] = len(sub)
    if len(sub) == 0:
        continue
    n = min(TARGET_PER_YEAR, len(sub))
    sample_frames.append(sub.sample(n=n, random_state=42))

if len(sample_frames) > 0:
    df_sampled = pd.concat(sample_frames).reset_index(drop=True)
else:
    df_sampled = pd.DataFrame(columns=df_comments.columns)

print("Counts by year (found):")
for y in YEARS:
    print(f"  {y}: {counts_by_year.get(y,0)}")

print("Final sampled size:", len(df_sampled))

# ------------- Save to SQLite and Parquet/CSV -------------
engine = create_engine(f"sqlite:///{DB_PATH}")
df_videos.to_sql("videos", engine, if_exists="replace", index=False)
df_comments.to_sql("comments", engine, if_exists="replace", index=False)
df_sampled.to_sql("comments_sampled", engine, if_exists="replace", index=False)

# create simple indices
with sqlite3.connect(DB_PATH) as conn:
    cur = conn.cursor()
    cur.execute("CREATE INDEX IF NOT EXISTS idx_comments_year ON comments(year)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_comments_vid ON comments(video_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_sampled_year ON comments_sampled(year)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_videos_id ON videos(video_id)")
    conn.commit()

# exports
import os
os.makedirs(PARQUET_DIR, exist_ok=True)
df_comments.to_parquet(os.path.join(PARQUET_DIR, "comments_all.parquet"), index=False)
df_sampled.to_parquet(os.path.join(PARQUET_DIR, "comments_sampled.parquet"), index=False)
df_videos.to_parquet(os.path.join(PARQUET_DIR, "videos.parquet"), index=False)

df_sampled.to_csv(os.path.join(PARQUET_DIR, "comments_sampled.csv"), index=False)

print(f"Saved DB: {DB_PATH}")
print(f"Saved Parquets/CSV in: {PARQUET_DIR}")

# ------------- quick sanity prints -------------
print("\nExample video rows:")
print(df_videos.head(3).to_dict(orient='records'))
print("\nExample comment rows (sampled):")
print(df_sampled.head(5).to_dict(orient='records'))
