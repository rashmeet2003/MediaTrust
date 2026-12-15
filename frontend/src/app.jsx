import React, { useState } from "react";

export default function App() {
  const [text, setText] = useState("");
  const [imageFile, setImageFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleImageChange = (e) => {
    const file = e.target.files?.[0] || null;
    setImageFile(file);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
  };

  const handleAnalyze = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      if (text.trim()) formData.append("text", text.trim());
      if (imageFile) formData.append("image", imageFile);

      const res = await fetch("http://127.0.0.1:8000/api/analyze", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`Server returned an error (Status ${res.status}).`);
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(
        err?.message ||
          "Could not connect to the backend API. Make sure uvicorn is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  const isHighRisk = result?.risk_tier === "HIGH RISK";
  const isMediumRisk = result?.risk_tier === "MEDIUM RISK";

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#090d16",
        color: "#f1f5f9",
        padding: "24px",
        fontFamily: "system-ui, sans-serif",
      }}
    >
      <div
        style={{
          maxWidth: "760px",
          margin: "0 auto",
          display: "flex",
          flexDirection: "column",
          gap: "20px",
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: "24px", fontWeight: 700 }}>
            MediaTrust — Real vs. Fake Clipping Check
          </h1>
          <p style={{ margin: "6px 0 0", fontSize: "14px", color: "#94a3b8" }}>
            Submit any news text or clipping image to see plain-language explanations of why it looks authentic, unverified, or suspicious.
          </p>
        </div>

        <form
          onSubmit={handleAnalyze}
          style={{
            background: "#111827",
            border: "1px solid #1f2937",
            borderRadius: "12px",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
            gap: "16px",
          }}
        >
          <div>
            <label
              style={{
                display: "block",
                fontSize: "14px",
                fontWeight: 600,
                marginBottom: "6px",
              }}
            >
              News Headline / Post Text (Optional if uploading an image)
            </label>
            <textarea
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste a news headline, claim, or social media post..."
              style={{
                width: "100%",
                boxSizing: "border-box",
                borderRadius: "8px",
                background: "#090d16",
                border: "1px solid #374151",
                padding: "10px",
                color: "#f8fafc",
                fontSize: "14px",
              }}
            />
          </div>

          <div>
            <label
              style={{
                display: "block",
                fontSize: "14px",
                fontWeight: 600,
                marginBottom: "6px",
              }}
            >
              News Clipping / Photo Upload (Optional)
            </label>
            <input type="file" accept="image/*" onChange={handleImageChange} />
            {previewUrl && (
              <img
                src={previewUrl}
                alt="Uploaded clipping preview"
                style={{
                  marginTop: "12px",
                  maxHeight: "220px",
                  borderRadius: "8px",
                  border: "1px solid #1f2937",
                }}
              />
            )}
          </div>

          <button
            type="submit"
            disabled={loading}
            style={{
              alignSelf: "flex-start",
              padding: "10px 18px",
              borderRadius: "8px",
              border: "none",
              background: "#0284c7",
              color: "#ffffff",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {loading ? "Analyzing..." : "Analyze Clipping"}
          </button>
        </form>

        {error && (
          <div
            style={{
              background: "#450a0a",
              border: "1px solid #dc2626",
              color: "#fecaca",
              borderRadius: "12px",
              padding: "14px",
              fontSize: "14px",
            }}
          >
            {error}
          </div>
        )}

        {result && (
          <section
            style={{
              borderRadius: "12px",
              padding: "20px",
              border: `1px solid ${
                isHighRisk ? "#dc2626" : isMediumRisk ? "#d97706" : "#059669"
              }`,
              background: isHighRisk
                ? "rgba(127, 29, 29, 0.25)"
                : isMediumRisk
                ? "rgba(120, 53, 15, 0.25)"
                : "rgba(6, 78, 59, 0.25)",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "10px",
              }}
            >
              <span style={{ fontWeight: 700, fontSize: "13px" }}>
                {isHighRisk
                  ? "FAKE / HIGH RISK"
                  : isMediumRisk
                  ? "UNVERIFIED / MEDIUM RISK"
                  : "AUTHENTIC / LOW RISK"}
              </span>
              <span style={{ fontSize: "13px", color: "#cbd5e1" }}>
                Threat Index: <strong>{result.threat_index}</strong> / 99
              </span>
            </div>

            <p
              style={{
                margin: "0 0 14px",
                fontSize: "16px",
                fontWeight: 600,
                lineHeight: 1.5,
              }}
            >
              {result.verdict_headline}
            </p>

            {result.extracted_text && (
              <div
                style={{
                  background: "#090d16",
                  border: "1px solid #1f2937",
                  borderRadius: "8px",
                  padding: "10px",
                  marginBottom: "14px",
                  fontSize: "13px",
                }}
              >
                <strong>Extracted OCR Text:</strong> {result.extracted_text}
              </div>
            )}

            <div>
              <h2
                style={{ margin: "0 0 8px", fontSize: "14px", fontWeight: 600 }}
              >
                Why It Looks This Way:
              </h2>
              <ul
                style={{
                  margin: 0,
                  paddingLeft: "20px",
                  display: "flex",
                  flexDirection: "column",
                  gap: "6px",
                  fontSize: "14px",
                }}
              >
                {result.explanations?.map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}