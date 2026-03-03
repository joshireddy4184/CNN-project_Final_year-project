"""
Run data download and training in one go.
Usage: python run_all.py
"""
import sys

def main():
    print("=" * 60)
    print("Step 1: Download datasets (FER2013)")
    print("=" * 60)
    try:
        import download_data
        download_data.download_fer2013()
        download_data.download_ckplus()
    except Exception as e:
        print(f"Download failed: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Step 2: Train stress detection model")
    print("=" * 60)
    try:
        import train
        train.main()
    except Exception as e:
        print(f"Training failed: {e}")
        raise

    print("\nDone. Model saved in models/. Run: python inference.py for webcam.")

if __name__ == "__main__":
    main()
