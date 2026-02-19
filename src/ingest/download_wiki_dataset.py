import kagglehub

print("Starting KaggleHub download...")

path = kagglehub.dataset_download(
    "wikimedia-foundation/wikipedia-structured-contents"
)

print("Dataset downloaded to:")
print(path)