import asyncio
import os
from mega.client import MegaNzClient

async def main():
    url = "https://mega.nz/folder/hMIDEBBJ#jzU5WOF7V5fQCgykEkOptA"
    output_dir = r"C:\EEG\data\ISRUC_S3\RawData"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Connecting to MEGA and starting download (this may take a few minutes for 1.35GB)...")
    async with MegaNzClient() as client:
        await client.download_url(url, output_dir=output_dir)
    print("Download finished!")

if __name__ == "__main__":
    asyncio.run(main())
