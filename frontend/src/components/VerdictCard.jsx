import React from "react";

export default function VerdictCard({ result }) {
  if (!result) return null;

  const isHighRisk = result.risk_tier === "HIGH RISK";
  const isMediumRisk = result.risk_tier === "MEDIUM RISK";

  const borderColor = isHighRisk ? "#dc2626" : isMediumRisk ? "#d97706" : "#059669";
  const bgColor = isHighRisk
    ? "rgba(127, 29, 29, 0.25)"
    : isMediumRisk
    ? "rgba(120, 53, 15, 0.25)"
    : "rgba(6, 78, 59, 0.25)";

  const tierLabel = isHighRisk
    ? "FAKE / HIGH RISK"
    : isMediumRisk
    ? "UNVERIFIED / MEDIUM RISK"
    : "AUTHENTIC / LOW RISK";

  return (
    <section
      style={{
        borderRadius: "12px",
        padding: "20px",
        border: `1px solid ${borderColor}`,
        background: bgColor,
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
        <span style={{ fontWeight: 700, fontSize: "13px" }}>{tierLabel}</span>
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
        <h2 style={{ margin: "0 0 8px", fontSize: "14px", fontWeight: 600 }}>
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
  );
}