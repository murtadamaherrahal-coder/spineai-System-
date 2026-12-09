import os, urllib.request, cv2, pydicom
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import matplotlib.pyplot as plt
import gradio as gr

MODEL_URL = "https://github.com/murtadamaherrahal-coder/spineai-System-/releases/download/v1.0-spineai/SpineAI_Pro_Final.pth"
if not os.path.exists("SpineAI_Pro_Final.pth"):
    print("Downloading SpineAI_Pro_Final.pth from GitHub Releases...")
    urllib.request.urlretrieve(MODEL_URL, "SpineAI_Pro_Final.pth")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bb = models.resnet34(weights=None)
nf = bb.fc.in_features
bb.fc = nn.Sequential(nn.Dropout(0.35))
custom_net = nn.ModuleDict({
    'bb': bb,
    'hc': nn.Linear(nf, 3),
    'hl': nn.Linear(nf, 3),
    'hr': nn.Linear(nf, 3)
}).to(dev)

if os.path.exists("SpineAI_Pro_Final.pth"):
    custom_net.load_state_dict(torch.load("SpineAI_Pro_Final.pth", map_location=dev), strict=False)
custom_net.eval()

sev_names = ["Normal / Mild", "Moderate", "Severe"]

def analyze_uploaded_dicoms(files):
    try:
        if not files:
            return None, "Please upload DICOM (.dcm) files first."
        paths = [f.name for f in files]
        slices = [pydicom.dcmread(f) for f in paths]
        slices.sort(key=lambda x: float(x.ImagePositionPatient[0]) if hasattr(x, 'ImagePositionPatient') else 0)
        vol = np.stack([s.pixel_array for s in slices], axis=-1)

        m_idx = vol.shape[2] // 2
        m_slice = vol[:, :, m_idx].astype(np.float32)
        m_norm = (m_slice - m_slice.min()) / (m_slice.max() - m_slice.min() + 1e-8)
        inp = cv2.resize(m_norm, (224, 224))
        inp_t = torch.tensor(np.stack([inp]*3, axis=0), dtype=torch.float32).unsqueeze(0).to(dev)
        inp_t.requires_grad = True

        feats = custom_net['bb'](inp_t)
        oc = custom_net['hc'](feats)
        ol = custom_net['hl'](feats)
        or_ = custom_net['hr'](feats)

        idx_c = oc.argmax(1).item()
        p_c = sev_names[idx_c]
        p_l = sev_names[ol.argmax(1).item()]
        p_r = sev_names[or_.argmax(1).item()]

        oc[0, idx_c].backward()
        grads = inp_t.grad.abs().max(dim=1)[0].squeeze().cpu().numpy()
        grads = cv2.resize(grads, (m_norm.shape[1], m_norm.shape[0]))
        grads = cv2.GaussianBlur(grads, (35, 35), 0)
        grads = np.uint8(255 * (grads / (grads.max() + 1e-8)))
        hmap_col = cv2.cvtColor(cv2.applyColorMap(grads, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        img_rgb = np.stack([np.uint8(255 * m_norm)] * 3, axis=-1)
        gcam = cv2.addWeighted(img_rgb, 0.65, hmap_col, 0.35, 0)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(m_norm, cmap='gray')
        axes[0].set_title("1. Mid-Sagittal Lumbar MRI", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(gcam)
        axes[1].set_title("2. AI Attention Heatmap (Grad-CAM)", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        plt.tight_layout()

        is_severe = ("Moderate" in [p_c, p_l, p_r]) or ("Severe" in [p_c, p_l, p_r])
        rep = [
            "="*60,
            "SPINE-AI CLINICAL DECISION SUPPORT REPORT",
            "="*60,
            "\n[1] AI Severity Assessment (L4-L5 Lumbar Level):",
            f"  - Central Canal Stenosis: {p_c}",
            f"  - Left Neural Foramina:   {p_l}",
            f"  - Right Neural Foramina:  {p_r}",
            "\n[2] Clinical Management Protocol (NASS & NICE Guidelines):"
        ]
        if is_severe:
            rep.extend([
                "  * ALERT: Significant Canal / Foraminal Narrowing Detected.",
                "  * Phase 1 (Weeks 1-6 | Conservative): Maintain light activity, short-course NSAIDs (MD supervised), McKenzie physical therapy.",
                "  * Phase 2 (>6 Weeks Persistent Radiculopathy): Consider Transforaminal Epidural Steroid Injection.",
"  * Phase 3 (Surgical Evaluation): Microdiscectomy / Decompression if conservative care fails (6-12 wks) or motor deficit progresses."
            ])
        else:
            rep.extend([
                "  * Status: No severe canal or foraminal stenosis detected at L4-L5.",
                "  * Recommendation: Routine clinical follow-up, posture ergonomics, and core stabilization exercises."
            ])
        rep.extend([
            "\n[!] RED FLAGS (Immediate Emergency Referral):",
            "  - Urinary/bowel retention or saddle anesthesia (Cauda Equina Syndrome).",
            "="*60
        ])
        return fig, "\n".join(rep)
    except Exception as e:
        return None, f"Error processing DICOM files: {str(e)}"

with gr.Blocks(title="SpineAI Clinical System") as demo:
    gr.Markdown("# SpineAI: Lumbar Disc Herniation & Stenosis AI System")
    gr.Markdown("Upload Sagittal MRI slices (.dcm) to run AI severity classification, Grad-CAM visualization, and NASS/NICE clinical guidelines.")
    in_files = gr.File(file_count="multiple", label="Upload Patient .dcm Files")
    btn_up = gr.Button("Analyze MRI Scan", variant="primary")
    out_p = gr.Plot(label="Visual Analysis & Attention Heatmap")
    out_r = gr.Textbox(label="Clinical Report & Guidelines", lines=16)
    btn_up.click(analyze_uploaded_dicoms, inputs=in_files, outputs=[out_p, out_r])

if name == "main":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
