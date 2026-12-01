// Compatibility for an already running server that has not exposed image URLs yet.
function storedUploadUrl(imagePath) {
  const filename = String(imagePath || "").split(/[\\/]/).pop();
  return /\.(png|jpe?g|bmp|webp|tiff?)$/i.test(filename)
    ? "/uploads/" + encodeURIComponent(filename) : "";
}
