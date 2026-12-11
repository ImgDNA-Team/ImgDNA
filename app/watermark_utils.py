import cv2
import numpy as np

# ImgDNA Project - Person 2: Invisible Watermarking Module
# Developed for handling image invisible watermarking embedding and extraction.

# Marks the end of the hidden text (bits 11111010 11001110 = bytes 0xFA 0xCE).
DELIMITER_BITS = "1111101011001110"
DELIMITER_BYTES = b"\xfa\xce"


class InvisibleWatermark:
    def __init__(self):
        # Initializing basic settings for watermark processing
        pass

    def embed_watermark(self, image_path, watermark_text, output_path):
        """
        Embed a hidden text watermark into the image using LSB technique.
        Save the result as PNG (JPEG compression destroys LSB data).
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Error: Image path is invalid or image not found.")

        # Convert text to binary format
        binary_watermark = "".join(format(ord(i), "08b") for i in watermark_text)
        binary_watermark += DELIMITER_BITS  # marks the end of the text

        flat_image = image.flatten()

        if len(binary_watermark) > len(flat_image):
            raise ValueError("Error: The watermark text is too large for this image!")

        # Modify the least significant bit of pixels
        # (0xFE instead of ~1: ~1 is negative and overflows uint8 on NumPy 2)
        for i in range(len(binary_watermark)):
            flat_image[i] = (flat_image[i] & 0xFE) | int(binary_watermark[i])

        watermarked_image = flat_image.reshape(image.shape)
        cv2.imwrite(output_path, watermarked_image)
        print(f"Success: Watermarked image saved at {output_path}")

    def extract_watermark(self, image_path, max_chars=100):
        """
        Extract the hidden text watermark from the image.

        Returns the text, or an empty string when no watermark is present.
        A watermark only counts as present if the end delimiter is found and
        every character before it is printable ASCII; random image noise
        therefore never comes back as a "watermark".
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Error: Image path is invalid or image not found.")

        flat_image = image.flatten()

        # Only the first (max_chars + delimiter) bytes can hold the watermark.
        n_bits = min(len(flat_image), (max_chars + len(DELIMITER_BYTES)) * 8)
        n_bits -= n_bits % 8
        if n_bits == 0:
            return ""
        bits = (flat_image[:n_bits] & 1).astype(np.uint8)
        data = np.packbits(bits).tobytes()  # MSB first, same as format(x, "08b")

        end = data.find(DELIMITER_BYTES)
        if end <= 0:
            return ""

        payload = data[:end]
        if any(b < 32 or b > 126 for b in payload):
            return ""
        return payload.decode("ascii")


if __name__ == "__main__":
    # Test run for the watermark utility
    wm = InvisibleWatermark()
    # Example usage:
    # wm.embed_watermark("input.jpg", "ImgDNA_Secure", "output.png")
    # print(wm.extract_watermark("output.png"))
