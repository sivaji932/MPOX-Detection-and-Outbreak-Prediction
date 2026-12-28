const ONE_MB = 1024 * 1024;

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(objectUrl);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error('Failed to decode image for compression.'));
    };
    img.src = objectUrl;
  });
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error('Canvas failed to encode compressed image.'));
          return;
        }
        resolve(blob);
      },
      type,
      quality
    );
  });
}

export function formatFileSizeMB(bytes) {
  return `${(bytes / ONE_MB).toFixed(2)} MB`;
}

/**
 * Compresses an image File to <= maxBytes (default 1 MB) using iterative
 * dimension scaling and JPEG quality reduction.
 */
export async function compressImageIfNeeded(file, maxBytes = ONE_MB) {
  if (!file || file.size <= maxBytes) {
    return {
      file,
      compressed: false,
      originalSize: file ? file.size : 0,
      finalSize: file ? file.size : 0,
    };
  }

  const img = await loadImageElement(file);
  const srcWidth = img.naturalWidth || img.width;
  const srcHeight = img.naturalHeight || img.height;

  if (!srcWidth || !srcHeight) {
    throw new Error('Image has invalid dimensions.');
  }

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context is not available.');
  }

  const maxDimensions = [1600, 1280, 1024, 800, 640];
  const qualities = [0.85, 0.72, 0.58, 0.45, 0.35];

  let bestBlob = null;

  for (const maxDim of maxDimensions) {
    const scale = Math.min(1, maxDim / Math.max(srcWidth, srcHeight));
    const targetWidth = Math.max(1, Math.round(srcWidth * scale));
    const targetHeight = Math.max(1, Math.round(srcHeight * scale));

    canvas.width = targetWidth;
    canvas.height = targetHeight;
    ctx.clearRect(0, 0, targetWidth, targetHeight);
    ctx.drawImage(img, 0, 0, targetWidth, targetHeight);

    for (const quality of qualities) {
      const blob = await canvasToBlob(canvas, 'image/jpeg', quality);
      if (!bestBlob || blob.size < bestBlob.size) {
        bestBlob = blob;
      }
      if (blob.size <= maxBytes) {
        const baseName = file.name.replace(/\.[^/.]+$/, '') || 'image';
        const compressedFile = new File([blob], `${baseName}.jpg`, {
          type: 'image/jpeg',
          lastModified: Date.now(),
        });
        return {
          file: compressedFile,
          compressed: true,
          originalSize: file.size,
          finalSize: compressedFile.size,
        };
      }
    }
  }

  throw new Error(
    `Unable to compress image below ${formatFileSizeMB(maxBytes)} (smallest attempt was ${formatFileSizeMB(
      bestBlob ? bestBlob.size : file.size
    )}).`
  );
}
