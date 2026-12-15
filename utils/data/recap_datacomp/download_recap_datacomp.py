"""
Downloads a shuffled sample of Recap-DataComp-1B with its LLaMA-3 recaptions.
It reads only the needed columns of the metadata and writes, under <output_dir>/:
- candidates.parquet holds the shuffled rows of randomly chosen metadata files.
- raw/<shard>.tar holds <key>.jpg, the centred square at 512, and <key>.txt, the
recaption, for shard_size images.
- index/<shard>.parquet holds the rows saved in each shard, with their candidate rank.
"""
# Importing Libraries
import io, tarfile, time
import numpy as np
import requests
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfFileSystem

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
warnings.filterwarnings("ignore")
from utils.data.sd3_features import center_square


# Select Candidates
def select_candidates(
	repo_dir: str,
	columns: list,
	num_candidates: int,
	seed: int,
) -> pa.Table:
	"""
	Reads metadata files in a seeded random order until they hold num_candidates rows,
	then shuffles their rows and keeps the first num_candidates.

	Args:
		repo_dir (str): Path of the dataset on the Hugging Face Hub.
		columns (list): Columns to keep.
		num_candidates (int): Rows kept after shuffling.
		seed (int): Seed of the file order and of the shuffle.

	Returns:
		pa.Table: The candidates in shuffled order, with their rank.
	"""
	# Metadata files in a seeded random order
	fs = HfFileSystem()
	files = sorted(fs.glob(f"{repo_dir}/data/train_data/*.parquet"))
	assert len(files) > 0, f"No metadata files in {repo_dir}/data/train_data"
	rng = np.random.default_rng(seed)
	order = rng.permutation(len(files))

	# Read files until they hold num_candidates rows
	tables, num_rows = [], 0
	for position in order:
		with fs.open(files[position], "rb") as f:
			table = pq.read_table(f, columns=columns)
		tables.append(table)
		num_rows += len(table)
		print (f"Read {files[position]}, rows {num_rows}", flush=True)
		if num_rows >= num_candidates:
			break
	assert num_rows >= num_candidates, f"Only {num_rows} rows in the metadata"

	# Shuffle and keep the first num_candidates
	candidates = pa.concat_tables(tables)
	chosen = rng.permutation(len(candidates))[:num_candidates]
	candidates = candidates.take(pa.array(chosen))
	return candidates.append_column("rank", pa.array(np.arange(num_candidates)))


# Fetch One Image
def fetch_image(url: str, resolution: int, timeout: float) -> bytes:
	"""
	Downloads an image, crops the centred square, resizes it and encodes it as JPEG.

	Args:
		url (str): Address of the image.
		resolution (int): Output side length.
		timeout (float): Seconds to wait for the server.

	Returns:
		bytes: The JPEG, or None when the link is dead or the file is broken.
	"""
	# Dead links and broken files skip the row
	headers = {
		"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research dataset download"
	}
	try:
		response = requests.get(url, timeout=timeout, headers=headers)
		response.raise_for_status()
		image = ImageOps.exif_transpose(Image.open(io.BytesIO(response.content)))
		image = image.convert("RGB")
	except Exception:
		return None

	# Crop, resize and encode
	image = center_square(image).resize((resolution, resolution), Image.LANCZOS)
	buffer = io.BytesIO()
	image.save(buffer, format="JPEG", quality=95)
	return buffer.getvalue()


# Main function
def main(
	repo_dir: str,
	output_dir: str,
	num_candidates: int,
	num_images: int,
	shard_size: int,
	resolution: int,
	num_threads: int,
	chunk_size: int,
	timeout: float,
	seed: int,
) -> None:
	"""
	Selects the candidates, then downloads them in shuffled order into tar shards until
	num_images are saved. A rerun resumes after the last complete shard.

	Args:
		repo_dir (str): Path of the dataset on the Hugging Face Hub.
		output_dir (str): Dataset folder.
		num_candidates (int): Shuffled rows kept as candidates.
		num_images (int): Images to save.
		shard_size (int): Images per tar.
		resolution (int): Side length of the saved images.
		num_threads (int): Parallel downloads.
		chunk_size (int): Candidates fetched between writes.
		timeout (float): Seconds to wait for a server.
		seed (int): Seed of the shuffle.
	"""
	raw_dir = os.path.join(output_dir, "raw")
	index_dir = os.path.join(output_dir, "index")
	candidates_path = os.path.join(output_dir, "candidates.parquet")
	assert num_images % shard_size == 0, "num_images must be a multiple of shard_size"

	# Candidates, selected once
	if not os.path.exists(candidates_path):
		columns = ["key", "url", "re_caption", "org_caption", "sha256"]
		os.makedirs(output_dir, exist_ok=False)
		candidates = select_candidates(repo_dir, columns, num_candidates, seed)
		pq.write_table(candidates, candidates_path)
	candidates = pq.read_table(candidates_path).to_pylist()
	print ("Candidates:", len(candidates), flush=True)

	# Resume after the last complete shard
	os.makedirs(raw_dir, exist_ok=True)
	os.makedirs(index_dir, exist_ok=True)
	partial = [name for name in os.listdir(raw_dir) if name.endswith(".tmp")]
	assert not partial, f"Partial shards from an earlier run: {partial}"
	done = sorted(os.listdir(index_dir))
	shard, saved, start = len(done), len(done) * shard_size, 0
	if done:
		last = pq.read_table(os.path.join(index_dir, done[-1]))
		start = last.column("rank").to_numpy().max() + 1
	print (f"Resuming at shard {shard}, saved {saved}, candidate {start}", flush=True)

	# Download in shuffled order
	tar, rows = None, []
	attempted, started = 0, time.time()
	pool = ThreadPoolExecutor(num_threads)
	for begin in range(start, len(candidates), chunk_size):
		chunk = candidates[begin:begin + chunk_size]
		images = list(pool.map(
			fetch_image, [c["url"] for c in chunk],
			[resolution] * len(chunk), [timeout] * len(chunk),
		))
		attempted += len(chunk)

		for candidate, image in zip(chunk, images):
			if image is None:
				continue

			# Open a shard
			if tar is None:
				tar_path = os.path.join(raw_dir, f"{shard:05d}.tar")
				tar = tarfile.open(tar_path + ".tmp", "w")

			# Image and caption
			caption = candidate["re_caption"].encode()
			for suffix, data in [(".jpg", image), (".txt", caption)]:
				info = tarfile.TarInfo(candidate["key"] + suffix)
				info.size = len(data)
				tar.addfile(info, io.BytesIO(data))
			rows.append(candidate)

			# Close a full shard, then record it
			if len(rows) == shard_size:
				tar.close()
				os.rename(tar_path + ".tmp", tar_path)
				index_path = os.path.join(index_dir, f"{shard:05d}.parquet")
				pq.write_table(pa.Table.from_pylist(rows), index_path)
				saved += len(rows)
				shard, tar, rows = shard + 1, None, []
				print (f"Shard {shard - 1} saved, total {saved}", flush=True)
				if saved == num_images:
					break

		# Progress
		rate = attempted / (time.time() - started)
		print (
			f"Candidates {begin + len(chunk)}, saved {saved + len(rows)}, "
			f"{rate:.0f} links/s", flush=True,
		)
		if saved == num_images:
			break
	pool.shutdown()

	assert saved == num_images, f"Saved only {saved} images. Raise num_candidates."
	print ("Done:", saved, "images in", shard, "shards", flush=True)


# Main Execution
if __name__ == "__main__":
	main(
		repo_dir="datasets/UCSC-VLAA/Recap-DataComp-1B",
		output_dir="datasets/recap_datacomp_1m",
		num_candidates=2000000,
		num_images=1000000,
		shard_size=5000,
		resolution=512,
		num_threads=64,
		chunk_size=2000,
		timeout=10.0,
		seed=0,
	)
