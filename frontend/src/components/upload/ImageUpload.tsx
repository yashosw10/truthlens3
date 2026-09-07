import { type FormEvent, useEffect, useRef, useState } from "react";

export default function ImageUpload() {
    const [droppedFile, setDroppedFile] = useState<File | null>(null);
    const [previewUrl, setPreviewUrl] = useState<string | null>(null);
    const [isDragOver, setIsDragOver] = useState(false);
    const fileInputRef = useRef<HTMLInputElement>(null);

      useEffect(() => {
        function onNavFilePicked(e: Event) {
          const file = (e as CustomEvent<File>).detail;
          if (file) applyFile(file);
        }
        window.addEventListener("truthlens:filePicked", onNavFilePicked);
        return () =>
          window.removeEventListener("truthlens:filePicked", onNavFilePicked);
        // eslint-disable-next-line react-hooks/exhaustive-deps
      }, []);

    function applyFile(file: File) {
      if (file.type !== "image/jpeg") {
        alert("Only JPEG / JPG images are accepted.");
        return;
      }
      setDroppedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
    }

      function handleDragOver(e: React.DragEvent) {
        e.preventDefault();
        setIsDragOver(true);
      }

      function handleDragLeave() {
        setIsDragOver(false);
      }

      function handleDrop(e: React.DragEvent) {
        e.preventDefault();
        setIsDragOver(false);
        const file = e.dataTransfer.files[0];
        if (file) applyFile(file);
      }

      function handleFileInputChange(e: React.ChangeEvent<HTMLInputElement>) {
        const file = e.target.files?.[0];
        if (file) applyFile(file);
      }

      function handleClearImage() {
        setDroppedFile(null);
        setPreviewUrl(null);
        if (fileInputRef.current) fileInputRef.current.value = "";
      }

      function handleAnalyze() {
        if (!droppedFile) return;
        // TODO: wire up to AI analysis API
        console.log("Analyzing:", droppedFile.name);
      }

  return (
    <div className="flex w-full md:px-10 justify-center overflow-hidden">
      <div className="relative w-full h-64 sm:h-80 md:h-full rounded-3xl md:rounded-4xl overflow-hidden">
        {/* Blurred background image */}
        <img
          src="/images/cat_ai.jpg"
          alt=""
          aria-hidden="true"
          className="absolute inset-0 w-full h-full object-cover blur-2xl scale-110"
        />

        {/* Dark overlay */}
        <div className="absolute inset-0 bg-black/40" />

        {/* Drop zone */}
        <div
          id="image-dropzone"
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !droppedFile && fileInputRef.current?.click()}
          className={[
            "absolute inset-0 m-4 sm:m-6 flex flex-col items-center justify-center rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer select-none",
            isDragOver
              ? "border-blue-400 bg-blue-500/20 scale-[1.01]"
              : "border-white/40 bg-white/5 hover:bg-white/10 hover:border-white/60",
          ].join(" ")}
        >
          {previewUrl ? (
            <>
              <img
                src={previewUrl}
                alt="Preview"
                className="max-h-[55%] sm:max-h-[60%] max-w-full rounded-xl object-contain shadow-xl"
              />
              <p className="mt-2 text-xs sm:text-sm text-white/70 truncate max-w-[80%] text-center">
                {droppedFile?.name}
              </p>
              <div className="flex gap-3 mt-3">
                <button
                  id="analyze-btn"
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleAnalyze();
                  }}
                  className="px-5 py-2 bg-blue-500 hover:bg-blue-600 active:scale-95 text-white text-sm font-semibold rounded-xl shadow-lg transition-all duration-150 cursor-pointer"
                >
                  Analyze
                </button>
                <button
                  id="clear-image-btn"
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleClearImage();
                  }}
                  className="px-4 py-2 bg-white/10 hover:bg-white/20 active:scale-95 text-white text-sm rounded-xl transition-all duration-150 cursor-pointer"
                >
                  Clear
                </button>
              </div>
            </>
          ) : (
            <>
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-10 h-10 sm:w-14 sm:h-14 text-white/60 mb-3"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.5}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
                />
              </svg>
              <p className="text-white font-semibold text-sm sm:text-base text-center px-2">
                {isDragOver ? "Drop it here!" : "Drag & drop an image"}
              </p>
              <p className="text-white/50 text-xs sm:text-sm mt-1 text-center px-2">
                or tap to select from your device
              </p>
              <p className="text-white/30 text-xs mt-3">
                JPEG / JPG · 1 image only
              </p>
            </>
          )}
        </div>

        {/* Hidden file input */}
        <input
          ref={fileInputRef}
          id="image-file-input"
          type="file"
          accept=".jpg,.jpeg,image/jpeg"
          className="hidden"
          onChange={handleFileInputChange}
        />
      </div>
    </div>
  );
}
