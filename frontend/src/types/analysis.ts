export interface PredictionResponse {
  probability: number;
  classification: "Authentic" | "Likely AI-Generated" | "Inconclusive";
  heatmap_base64?: string;
  metadata?: {
    exif?: Record<string, string>;
    c2pa?: {
      has_c2pa_manifest: boolean;
      signer?: string;
      software_agent?: string;
    };
    error?: string;
  };
}
