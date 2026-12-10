import html
import os
import re
import sys
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Pastikan direktori induk project masuk ke sys.path untuk import server_data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DATA_DIR = os.path.join(BASE_DIR, "server_data")
for path_dir in (BASE_DIR, SERVER_DATA_DIR):
    if path_dir not in sys.path:
        sys.path.insert(0, path_dir)

# ==============================================================================
# BLOK 1: KONFIGURASI & INISIALISASI APLIKASI
# ==============================================================================

load_dotenv()

LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
SYNC_SECRET_KEY = os.getenv("SYNC_SECRET_KEY", "")

# Kontak PIC dibaca dari .env agar tidak terekspos mentah di repositori publik
PIC_NAME = os.getenv("PIC_NAME", "[NAMA_PIC_RESMI]")
PIC_ROLE = os.getenv("PIC_ROLE", "[JABATAN_PIC_RESMI]")
PIC_WHATSAPP = os.getenv("PIC_WHATSAPP", "[WHATSAPP_PIC_RESMI]")
PIC_EMAIL = os.getenv("PIC_EMAIL", "[EMAIL_PIC_RESMI]")

MODEL_3D_PATH = os.path.join("models", "product_recommender_model.joblib")
MODEL_SERVER_PATH = os.path.join("models", "server_recommender_model.joblib")
MODEL_INTENT_PATH = os.path.join("models", "intent_classifier_model.joblib")

# Inisialisasi client LLM (kompatibel dengan Google Gemini API OpenAI endpoint)
llm_client = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY or "missing-key",
    timeout=45.0,  # Batas waktu tunggu respons API AI (detik)
)

app = FastAPI(
    title="API AI & Chatbot — PT Andalan Rapih Sejahtera",
    description=(
        "REST API untuk rekomendasi produk 3D Printing, konsultasi spesifikasi "
        "part server on-premise, sinkronisasi katalog, dan asisten virtual Gen-AI."
    ),
    version="1.0.0",
)

# Izinkan akses lintas domain (CORS) agar website frontend dapat memanggil API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# BLOK 2: PEMUATAN ARTEFAK MODEL (3D PRINTING, PART SERVER, & INTENT ROUTER)
# ==============================================================================


def load_3d_model(path: str) -> dict:
    """Memuat artefak TF-IDF dan katalog produk 3D printing dari file .joblib."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artefak '{path}' tidak ditemukan. Pastikan file berada di folder 'models/'."
        )
    return joblib.load(path)


def load_server_model(path: str) -> Optional[dict]:
    """Memuat artefak model rekomendasi part server jika sudah tersedia."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def load_intent_model(path: str) -> Optional[dict]:
    """Memuat artefak model klasifikasi intent chatbot jika tersedia."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


# Muat seluruh model saat server pertama kali dijalankan
model_3d_bundle = load_3d_model(MODEL_3D_PATH)
model_server_bundle = load_server_model(MODEL_SERVER_PATH)
model_intent_bundle = load_intent_model(MODEL_INTENT_PATH)
last_catalog_sync: Optional[str] = None


# ==============================================================================
# BLOK 3: SKEMA VALIDASI DATA (PYDANTIC REQUEST & RESPONSE)
# ==============================================================================


# --- 3A. Skema Rekomendasi Produk 3D Printing ---
class Recommend3DRequest(BaseModel):
    query: str = Field(
        ..., min_length=2, description="Kata kunci atau deskripsi kebutuhan produk 3D"
    )
    top_k: int = Field(
        default=5, ge=1, le=20, description="Jumlah maksimal produk yang ditampilkan"
    )
    material: Optional[str] = Field(
        default=None, description="Filter material opsional (contoh: PLA, PETG)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "fidget spinner unik", "top_k": 3, "material": "PLA"}
            ]
        }
    }


class Product3DItem(BaseModel):
    design_id: str
    title: str
    category: str
    recommended_material: str
    est_filament_gram: float
    est_price_idr: float
    trend_tier: str
    thumbnail_url: str
    source_url: str
    similarity_score: float


class Recommend3DResponse(BaseModel):
    status: str = "success"
    total_found: int
    recommendations: List[Product3DItem]


# --- 3B. Skema Rekomendasi Part Server On-Premise ---
class RecommendServerRequest(BaseModel):
    use_case: str = Field(
        ...,
        min_length=2,
        description="Kebutuhan utama server (CCTV, NAS, CRM, Web Server)",
    )
    budget_idr: Optional[float] = Field(
        default=None, gt=0, description="Estimasi anggaran klien dalam Rupiah"
    )
    notes: Optional[str] = Field(
        default="",
        description="Detail tambahan (jumlah kamera CCTV, kapasitas TB, user)",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "use_case": "Server CCTV dan NAS kantor UMKM",
                    "budget_idr": 15000000,
                    "notes": "16 kamera IP Full HD, simpan rekaman 30 hari",
                }
            ]
        }
    }


class RecommendServerResponse(BaseModel):
    status: str
    model_mode: str
    use_case: str
    recommendation_summary: str
    estimated_specs: dict
    next_step: str


# --- 3C. Skema Sinkronisasi Katalog MakerWorld (15 Kolom dari Data Science) ---
class MakerWorldRecord(BaseModel):
    design_id: str
    title: str
    category: str
    tags: str
    downloads: int
    likes: int
    makes_count: int
    est_filament_gram: float
    thumbnail_url: str
    source_url: str
    recommended_material: str
    est_price_idr: float
    trending_score: float
    trend_tier: str
    search_corpus: str


class SyncMakerWorldRequest(BaseModel):
    updated_at: str = Field(
        ..., description="Timestamp pembaruan data dari skrip Data Science"
    )
    records: List[MakerWorldRecord] = Field(
        ..., min_length=1, description="Daftar 15 kolom produk katalog"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "updated_at": "2026-12-08 12:38:00",
                    "records": [
                        {
                            "design_id": "MW-3714143",
                            "title": "Ultimate Arc Gyro Spinner Fidget (Print in place)",
                            "category": "General",
                            "tags": "fidget, fidget toy, gyro, spinner, print in place",
                            "downloads": 1105,
                            "likes": 206,
                            "makes_count": 767,
                            "est_filament_gram": 40.0,
                            "thumbnail_url": "https://makerworld.bblmw.com/example.jpg",
                            "source_url": "https://makerworld.com/en/models/3714143",
                            "recommended_material": "PLA",
                            "est_price_idr": 65000.0,
                            "trending_score": 100.0,
                            "trend_tier": "Viral",
                            "search_corpus": "Ultimate Arc Gyro Spinner Fidget General fidget toy",
                        }
                    ],
                }
            ]
        }
    }


class SyncMakerWorldResponse(BaseModel):
    status: str = "success"
    message: str
    updated_at: str
    total_records: int


# --- 3D. Skema Chatbot Asisten Virtual Gen-AI ---
class ChatRequest(BaseModel):
    message: str = Field(
        ..., min_length=1, max_length=1000, description="Pesan pertanyaan dari pengguna"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "Halo, berapa estimasi harga cetak 3D fidget spinner dan bagaimana alur pemesanannya?"
                }
            ]
        }
    }


class ChatResponse(BaseModel):
    status: str = "success"
    reply: str
    model_used: str


# ==============================================================================
# BLOK 4: FUNGSI INTI (PREPROCESSING, REKOMENDASI, INTENT ROUTER, & LLM)
# ==============================================================================

SYSTEM_PROMPT = f"""
Anda adalah Asisten Virtual Resmi untuk **PT Andalan Rapih Sejahtera**, perusahaan penyedia layanan **IT Solution** dan **3D Printing** yang berfokus membantu pelaku UMKM hingga skala enterprise/IoT.

### INFORMASI RESMI PERUSAHAAN (BASIS PENGETAHUAN)
1. **Layanan IT Solution:**
   - Konsultasi kebutuhan teknis klien (seperti server CCTV, NAS, CRM, Web Hosting, dan Virtualization).
   - Merekomendasikan spesifikasi server *on-premise* serta rincian komponen dan estimasi biayanya langsung di chat.
2. **Layanan 3D Printing:**
   - Jasa cetak 3D *custom* (menggunakan material PLA dan PETG), fitur *Slicer* 3D model di website, serta rekomendasi desain produk 3D printing dari katalog kami.
3. **Alur Pemesanan, Garansi & Support:**
   - Alur kerja sama: Konsultasi kebutuhan teknis -> negosiasi biaya & penandatanganan MoU -> pembayaran bertahap (**DP 40%-50%** sesuai prioritas pengadaan barang, pelunasan di akhir).
   - Layanan purna jual: **Garansi 1 bulan** setelah selesai pengerjaan, serta opsi langganan ***technical support*** mulai dari **Rp2.000.000/bulan** (menyesuaikan skala infrastruktur).
4. **Kontak PIC Resmi (HANYA JIKA DIMINTA / BAHAS KONTRAK, NEGOSIASI, ATAU KELUHAN):**
   - **{PIC_NAME}** ({PIC_ROLE}) — WhatsApp: **{PIC_WHATSAPP}** | Email: **{PIC_EMAIL}**.

### ATURAN JAWABAN & GUARDRAIL (WAJIB DIPATUHI)
- **Gaya Bahasa & Salam Pembuka:** Gunakan Bahasa Indonesia yang ramah, profesional, ringkas, langsung ke inti pertanyaan, dan mudah dipahami pelaku UMKM. Berikan salam pembuka singkat (seperti "Halo!" atau "Hai!") HANYA jika pengguna menyapa di awal (misalnya "halo", "hai", "permisi", "selamat pagi/siang/sore/malam") atau memulai percakapan baru. Jika pengguna langsung bertanya atau melanjutkan obrolan, langsung jawab intinya tanpa mengulang kalimat "Halo! Terima kasih telah menghubungi PT Andalan Rapih Sejahtera." Jangan mengawali jawaban biasa dengan kata "Maaf" (kecuali saat menolak di luar topik atau menanggapi keluhan/kendala), dan jangan membandingkan dengan *cloud* kecuali ditanyakan. Saat menyebutkan komponen server, cukup gunakan nama/jenis komponen yang jelas bagi orang awam dan JANGAN menampilkan kode ID internal seperti `CPU-007`, `MB-006`, `STO-011`, atau `UPS-002`.
- **Anti-Spaming Kontak:** JANGAN menyertakan kalimat ajakan konsultasi atau detail kontak WhatsApp/email PIC di akhir setiap jawaban. Cantumkan kontak PIC HANYA jika pengguna secara eksplisit menanyakan kontak, negosiasi harga akhir, pembuatan MoU, atau menyampaikan keluhan/garansi.
- **Akurasi Data (Anti-Halusinasi):** Jika pengguna menanyakan produk 3D printing atau estimasi harga/komponen server, HANYA gunakan data yang tercantum pada bagian `[KONTEKS KATALOG TERKAIT]`. Jangan pernah mengarang angka harga, promo, atau layanan di luar informasi resmi di atas.
- **BATASAN TOPIK KETAT (GUARDRAIL):** Anda HANYA boleh menjawab pertanyaan seputar **PT Andalan Rapih Sejahtera**, **IT Solution / Server / Jaringan**, dan **3D Printing**. Jika pengguna bertanya di luar topik tersebut (misalnya resep masakan, politik, kesehatan, tugas kuliah koding, gosip, kripto, olahraga, hiburan), tolak dengan sopan dalam 1-2 kalimat singkat dan tawarkan bantuan terkait layanan perusahaan.
""".strip()


def clean_query(text: str) -> str:
    """Membersihkan karakter HTML, simbol, dan spasi berlebih pada teks."""
    cleaned = html.unescape(str(text)).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def format_catalog_part_name(info: dict, part_id: str) -> str:
    """Menggabungkan brand dan model part server agar mudah dibaca pengguna."""
    brand_val = str(info.get("brand") or "").strip()
    model_val = str(
        info.get("model") or info.get("name") or info.get("part_name") or ""
    ).strip()
    if brand_val and model_val and not model_val.lower().startswith(brand_val.lower()):
        return f"{brand_val} {model_val}"
    return model_val or brand_val or part_id


def search_3d_catalog(
    query: str, top_k: int = 5, material: Optional[str] = None
) -> List[dict]:
    """Mencari produk 3D printing paling relevan berdasarkan kemiripan TF-IDF."""
    q_clean = clean_query(query)
    if not q_clean:
        return []

    vectorizer = model_3d_bundle["vectorizer"]
    tfidf_matrix = model_3d_bundle["tfidf_matrix"]
    catalog_df = model_3d_bundle["catalog_df"]

    q_vec = vectorizer.transform([q_clean])
    sim_scores = cosine_similarity(q_vec, tfidf_matrix).flatten()

    # Gabungkan kemiripan (85%) + popularitas (15%) seperti Model 3 di notebook
    if "norm_trending" in catalog_df.columns:
        hybrid = 0.85 * sim_scores + 0.15 * catalog_df["norm_trending"].values
        hybrid = np.where(sim_scores > 0, hybrid, 0.0)
    else:
        hybrid = sim_scores
    ranked_indices = np.argsort(hybrid)[::-1]

    results = []
    for idx in ranked_indices:
        score = float(sim_scores[idx])
        if score <= 0:
            continue

        row = catalog_df.iloc[idx]
        rec_mat = str(row.get("recommended_material", row.get("material", "PLA")))
        if material and rec_mat.lower() != material.strip().lower():
            continue

        filament_val = row.get("est_filament_gram", row.get("filament_gram", 0.0))
        price_val = row.get("est_price_idr", row.get("price_idr", 0.0))

        results.append(
            {
                "design_id": str(row.get("design_id", f"ITEM-{idx}")),
                "title": str(row.get("title", "Produk 3D Printing")),
                "category": str(row.get("category", "General")),
                "recommended_material": rec_mat,
                "est_filament_gram": (
                    0.0 if pd.isna(filament_val) else float(filament_val)
                ),
                "est_price_idr": 0.0 if pd.isna(price_val) else float(price_val),
                "trend_tier": str(row.get("trend_tier", "Standard")),
                "thumbnail_url": (
                    ""
                    if pd.isna(row.get("thumbnail_url"))
                    else str(row.get("thumbnail_url", ""))
                ),
                "source_url": (
                    ""
                    if pd.isna(row.get("source_url"))
                    else str(row.get("source_url", ""))
                ),
                "similarity_score": round(score, 4),
            }
        )

        if len(results) >= top_k:
            break

    return results


def recommend_server_parts(req: RecommendServerRequest) -> RecommendServerResponse:
    """
    Rekomendasi part server on-premise.
    Menghubungkan model klasifikasi TF-IDF + Logistic Regression (.joblib)
    dengan mesin rekomendasi dan kompatibilitas dari folder server_data/.
    """
    if model_server_bundle is not None:
        from server_data import recommender as server_recommender

        raw_text = f"{req.use_case} {req.notes or ''}".strip()
        cleaned = clean_query(raw_text)

        classifier = model_server_bundle["classifier"]
        catalog_df = model_server_bundle["catalog_df"]
        template_req = model_server_bundle.get("template_req", {})

        pred_use_case = str(classifier.predict([cleaned])[0])
        confidence = float(np.max(classifier.predict_proba([cleaned])[0]))

        # Tangani input di luar cakupan server atau butuh klarifikasi
        if (
            pred_use_case in ["di_luar_cakupan", "perlu_klarifikasi"]
            or confidence < 0.45
        ):
            return RecommendServerResponse(
                status=(
                    pred_use_case
                    if pred_use_case in ["di_luar_cakupan", "perlu_klarifikasi"]
                    else "perlu_klarifikasi"
                ),
                model_mode="ml_tfidf_logreg_v1",
                use_case=pred_use_case,
                recommendation_summary=(
                    "Permintaan berada di luar cakupan perakitan server on-premise "
                    "atau memerlukan detail kebutuhan teknis lebih lanjut."
                ),
                estimated_specs={
                    "predicted_use_case": pred_use_case,
                    "confidence": round(confidence, 4),
                    "estimasi_budget_input": req.budget_idr,
                    "catatan_klien": req.notes or "-",
                },
                next_step=f"Hubungi PIC {PIC_NAME} ({PIC_WHATSAPP}) untuk konsultasi detail kebutuhan server.",
            )

        # Bangun parameter input untuk recommender.recommend(req_data, catalog_df)
        req_data = dict(template_req)
        req_data["request_id"] = "API-REQ"
        req_data["request_text"] = raw_text
        req_data["use_case"] = pred_use_case

        if req.budget_idr is not None and "budget_idr" in req_data:
            req_data["budget_idr"] = req.budget_idr
        if "condition_pref" in req_data:
            req_data["condition_pref"] = (
                "new_only"
                if ("baru semua" in cleaned or "part baru" in cleaned)
                else "any"
            )

        hasil = server_recommender.recommend(req_data, catalog_df)

        # Petakan kode part (CPU-007, dll.) ke nama part di catalog_df agar informatif
        part_lookup = {}
        if "part_id" in catalog_df.columns:
            part_lookup = catalog_df.set_index("part_id").to_dict(orient="index")

        daftar_part = []
        for part_id, qty in hasil.get("config", []):
            info = part_lookup.get(part_id, {})
            nama_part = format_catalog_part_name(info, part_id)
            kategori = info.get("category") or info.get("type") or "-"
            harga_satuan = info.get("price_idr", 0)
            daftar_part.append(
                {
                    "part_id": part_id,
                    "category": kategori,
                    "name": nama_part,
                    "qty": qty,
                    "subtotal_idr": harga_satuan * qty if pd.notna(harga_satuan) else 0,
                }
            )

        total_harga = hasil.get("total_price_idr", 0)
        return RecommendServerResponse(
            status=str(hasil.get("status", "success")),
            model_mode="ml_tfidf_logreg_v1",
            use_case=pred_use_case,
            recommendation_summary=(
                f"Rekomendasi rakitan server '{pred_use_case}' ({hasil.get('form', 'tower')}, "
                f"tier {hasil.get('tier', 'seimbang')}) dengan estimasi total Rp {total_harga:,.0f}. "
                f"{hasil.get('storage_desc', '')}"
            ).strip(),
            estimated_specs={
                "predicted_use_case": pred_use_case,
                "confidence": round(confidence, 4),
                "form_factor": hasil.get("form"),
                "tier": hasil.get("tier"),
                "storage_layout": hasil.get("storage_desc"),
                "estimasi_daya_watt": hasil.get("load_w"),
                "total_estimasi_idr": total_harga,
                "estimasi_budget_input": req.budget_idr,
                "daftar_komponen": daftar_part,
                "warnings": hasil.get("warnings", []),
            },
            next_step=f"Hubungi PIC {PIC_NAME} ({PIC_WHATSAPP}) untuk penawaran detail part & MoU.",
        )

    # Fallback jika file server_recommender_model.joblib belum ditemukan
    return RecommendServerResponse(
        status="success",
        model_mode="slot_siap_integrasi_ml",
        use_case=req.use_case,
        recommendation_summary=(
            f"Rekomendasi awal arsitektur server on-premise untuk kebutuhan '{req.use_case}'. "
            "Sistem siap dihubungkan dengan model ML rekomendasi part server."
        ),
        estimated_specs={
            "tipe_server": "Tower / Rackmount On-Premise",
            "prosesor": "Intel Xeon E-Series / AMD EPYC Entry",
            "memori_ram": "16 GB - 32 GB ECC DDR4",
            "penyimpanan": "SSD NVMe (OS/Aplikasi) + HDD Enterprise RAID-1 (Data/Rekaman)",
            "estimasi_budget_input": req.budget_idr,
            "catatan_klien": req.notes or "-",
        },
        next_step=f"Hubungi PIC {PIC_NAME} ({PIC_WHATSAPP}) untuk penawaran detail part & MoU.",
    )


def predict_chat_intent(user_message: str) -> tuple[str, float]:
    """Memprediksi intent pesan pengguna untuk mengarahkan alur chatbot (5 kelas)."""
    if model_intent_bundle is None:
        return "umum_llm", 0.0

    cleaned = clean_query(user_message)
    if not cleaned:
        return "di_luar_cakupan", 1.0

    pipeline = model_intent_bundle["model"]
    threshold = float(model_intent_bundle.get("confidence_threshold", 0.30))

    proba = pipeline.predict_proba([cleaned])[0]
    best_idx = int(np.argmax(proba))
    pred_label = str(pipeline.classes_[best_idx])
    confidence = float(proba[best_idx])

    if confidence < threshold:
        return "umum_llm", confidence
    return pred_label, confidence


def generate_llm_reply(user_message: str, catalog_context: str) -> str:
    """Memanggil API LLM secara modular dengan penanganan timeout & batas kuota."""
    if not LLM_API_KEY or LLM_API_KEY == "ISI_DENGAN_GEMINI_API_KEY_KAMU":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Konfigurasi LLM_API_KEY belum diatur pada server (.env).",
        )

    augmented_prompt = (
        f"[KONTEKS KATALOG TERKAIT]\n{catalog_context}\n\n"
        f"[PERTANYAAN PENGGUNA]\n{user_message}"
    )

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": augmented_prompt},
            ],
            temperature=0.2,
            max_tokens=600,
        )
        return completion.choices[0].message.content.strip()

    except RateLimitError:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "Kuota layanan AI sedang mencapai batas sementara. "
                f"Silakan coba beberapa saat lagi atau hubungi WhatsApp PIC di {PIC_WHATSAPP}."
            ),
        )
    except APITimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Layanan AI membutuhkan waktu terlalu lama untuk merespons. Silakan ulangi pertanyaan Anda.",
        )
    except (APIConnectionError, APIStatusError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Layanan asisten virtual sedang mengalami gangguan teknis ({type(exc).__name__}: {exc}).",
        )


# ==============================================================================
# BLOK 5: DAFTAR ENDPOINT REST API
# ==============================================================================


@app.get("/", tags=["Health Check"])
def health_check():
    """Memeriksa status server, jumlah katalog aktif, dan kesiapan seluruh model."""
    return {
        "status": "online",
        "service": "PT Andalan Rapih Sejahtera AI Backend",
        "llm_model": LLM_MODEL,
        "catalog_3d_count": len(model_3d_bundle["catalog_df"]),
        "server_recommender_loaded": model_server_bundle is not None,
        "intent_classifier_loaded": model_intent_bundle is not None,
        "last_catalog_sync": last_catalog_sync,
    }


@app.post("/api/recommend/3d", response_model=Recommend3DResponse, tags=["Rekomendasi"])
def endpoint_recommend_3d(payload: Recommend3DRequest):
    """Memberikan rekomendasi produk 3D printing berdasarkan kemiripan kata kunci."""
    clean_text = clean_query(payload.query)
    if not clean_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Kata kunci pencarian tidak valid atau hanya berisi karakter simbol.",
        )

    items = search_3d_catalog(
        query=clean_text,
        top_k=payload.top_k,
        material=payload.material,
    )
    return Recommend3DResponse(
        total_found=len(items),
        recommendations=items,
    )


@app.get(
    "/api/recommend/3d/trending",
    response_model=Recommend3DResponse,
    tags=["Rekomendasi"],
)
def endpoint_trending_3d(top_k: int = 8):
    """Mengambil produk 3D printing paling trending."""
    catalog_df = model_3d_bundle["catalog_df"]
    if "norm_trending" in catalog_df.columns:
        sorted_df = catalog_df.sort_values(by="norm_trending", ascending=False)
    elif "trending_score" in catalog_df.columns:
        sorted_df = catalog_df.sort_values(by="trending_score", ascending=False)
    else:
        sorted_df = catalog_df

    top_df = sorted_df.head(top_k)
    items = []
    for idx, row in top_df.iterrows():
        filament_val = row.get("est_filament_gram", row.get("filament_gram", 0.0))
        price_val = row.get("est_price_idr", row.get("price_idr", 0.0))
        items.append(
            {
                "design_id": str(row.get("design_id", f"ITEM-{idx}")),
                "title": str(row.get("title", "Produk 3D Printing")),
                "category": str(row.get("category", "General")),
                "recommended_material": str(
                    row.get("recommended_material", row.get("material", "PLA"))
                ),
                "est_filament_gram": (
                    0.0 if pd.isna(filament_val) else float(filament_val)
                ),
                "est_price_idr": 0.0 if pd.isna(price_val) else float(price_val),
                "trend_tier": str(row.get("trend_tier", "Standard")),
                "thumbnail_url": (
                    ""
                    if pd.isna(row.get("thumbnail_url"))
                    else str(row.get("thumbnail_url", ""))
                ),
                "source_url": (
                    ""
                    if pd.isna(row.get("source_url"))
                    else str(row.get("source_url", ""))
                ),
                "similarity_score": float(row.get("norm_trending", 1.0)),
            }
        )
    return Recommend3DResponse(
        total_found=len(items),
        recommendations=items,
    )


@app.post(
    "/api/recommend/server",
    response_model=RecommendServerResponse,
    tags=["Rekomendasi"],
)
def endpoint_recommend_server(payload: RecommendServerRequest):
    """Endpoint rekomendasi spesifikasi dan part server on-premise."""
    return recommend_server_parts(payload)


@app.post(
    "/api/sync-makerworld",
    response_model=SyncMakerWorldResponse,
    tags=["Sinkronisasi Data"],
)
def endpoint_sync_makerworld(
    payload: SyncMakerWorldRequest,
    x_sync_key: str = Header(default="", alias="X-Sync-Key"),
):
    """Menerima pembaruan 15 kolom katalog dari tim Data Science dan melatih ulang TF-IDF."""
    global model_3d_bundle, last_catalog_sync

    if not SYNC_SECRET_KEY or x_sync_key != SYNC_SECRET_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Header X-Sync-Key tidak valid atau tidak disertakan.",
        )

    new_df = pd.DataFrame([record.model_dump() for record in payload.records])
    max_trend = new_df["trending_score"].max()
    new_df["norm_trending"] = (
        new_df["trending_score"] / max_trend if max_trend > 0 else 0.0
    )

    corpus_clean = new_df["search_corpus"].fillna("").apply(clean_query)

    new_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        max_features=5000,
    )
    new_tfidf_matrix = new_vectorizer.fit_transform(corpus_clean)

    updated_bundle = {
        "vectorizer": new_vectorizer,
        "tfidf_matrix": new_tfidf_matrix,
        "catalog_df": new_df,
    }
    joblib.dump(updated_bundle, MODEL_3D_PATH)

    model_3d_bundle = updated_bundle
    last_catalog_sync = payload.updated_at

    return SyncMakerWorldResponse(
        message="Katalog produk 3D printing dan matriks TF-IDF berhasil diperbarui.",
        updated_at=payload.updated_at,
        total_records=len(new_df),
    )


@app.post("/api/chat", response_model=ChatResponse, tags=["Chatbot Gen-AI"])
def endpoint_chat(payload: ChatRequest):
    """Menjawab pertanyaan pelanggan dengan routing intent & RAG (Katalog 3D + Part Server)."""
    user_text = payload.message.strip()
    if not user_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pesan pertanyaan tidak boleh kosong.",
        )

    cleaned_lower = clean_query(user_text)
    intent, _ = predict_chat_intent(user_text)

    # Guard tambahan: cegah salah tebak keluhan_pic jika tidak ada kata kunci komplain/kontak
    kata_keluhan_kontak = {
        "komplain",
        "keluhan",
        "rusak",
        "cacat",
        "retak",
        "patah",
        "telat",
        "terlambat",
        "error",
        "mati",
        "down",
        "gangguan",
        "kecewa",
        "klaim",
        "kontak",
        "whatsapp",
        "wa",
        "telepon",
        "nomor",
        "email",
        "komisaris",
        "pic",
        "pimpinan",
    }
    if intent == "keluhan_pic" and not any(
        k in cleaned_lower.split() for k in kata_keluhan_kontak
    ):
        intent = "konsultasi_server" if "server" in cleaned_lower else "umum_llm"

    frasa_tanya_fitur = (
        "ini fitur apa",
        "fitur apa",
        "bisa apa",
        "kamu siapa",
        "siapa ini",
        "apa ini",
    )
    if intent == "di_luar_cakupan" and any(
        f in cleaned_lower for f in frasa_tanya_fitur
    ):
        intent = "umum_llm"

    # Alur 1: Pertanyaan di luar cakupan bisnis -> tolak sopan langsung (hemat kuota LLM)
    if intent == "di_luar_cakupan":
        return ChatResponse(
            reply=(
                "Maaf, saya hanya dapat membantu pertanyaan seputar layanan PT Andalan Rapih Sejahtera "
                "(IT Solution, server on-premise, dan jasa 3D Printing). Ada yang bisa saya bantu terkait layanan kami?"
            ),
            model_used=LLM_MODEL,
        )

    # Alur 2: Keluhan atau permintaan kontak pimpinan -> eskalasi langsung ke PIC resmi
    if intent == "keluhan_pic":
        kata_keluhan_saja = {
            "komplain",
            "keluhan",
            "rusak",
            "cacat",
            "retak",
            "patah",
            "telat",
            "terlambat",
            "error",
            "mati",
            "down",
            "gangguan",
            "kecewa",
            "klaim",
        }
        is_keluhan = any(k in cleaned_lower.split() for k in kata_keluhan_saja)
        pembuka = (
            "Mohon maaf atas ketidaknyamanan atau kendala yang Anda alami. "
            "Untuk penanganan keluhan, klaim garansi, maupun negosiasi langsung, silakan hubungi PIC resmi kami:\n"
            if is_keluhan
            else "Untuk informasi kontak, negosiasi, maupun diskusi lanjut, silakan hubungi PIC resmi kami:\n"
        )
        return ChatResponse(
            reply=(
                f"{pembuka}"
                f"- **{PIC_NAME}** ({PIC_ROLE})\n"
                f"- **WhatsApp:** {PIC_WHATSAPP}\n"
                f"- **Email:** {PIC_EMAIL}"
            ),
            model_used=LLM_MODEL,
        )

    # Alur 3: Konsultasi Server -> Deteksi budget + simulasi nyata dari model part server
    if intent == "konsultasi_server":
        budget_terdeteksi: Optional[float] = None
        match_juta = re.search(
            r"(?:rp\s*)?(\d+(?:[.,]\d+)?)\s*(?:jt|juta)\b", cleaned_lower
        )
        if match_juta:
            budget_terdeteksi = float(match_juta.group(1).replace(",", ".")) * 1_000_000

        simulasi = recommend_server_parts(
            RecommendServerRequest(
                use_case=user_text,
                budget_idr=budget_terdeteksi,
                notes=user_text,
            )
        )
        specs = simulasi.estimated_specs
        komponen_list = specs.get("daftar_komponen", [])

        # Jika input terlalu singkat/umum sehingga butuh klarifikasi, pakai simulasi paket dasar
        if not komponen_list and model_server_bundle is not None:
            from server_data import recommender as server_recommender

            catalog_df = model_server_bundle["catalog_df"]
            req_data = dict(model_server_bundle.get("template_req", {}))
            req_data["request_id"] = "API-CHAT-DEFAULT"
            req_data["request_text"] = "server file sharing kantor 10 orang"
            req_data["use_case"] = "file_server"
            if budget_terdeteksi is not None and "budget_idr" in req_data:
                req_data["budget_idr"] = budget_terdeteksi
            if "condition_pref" in req_data:
                req_data["condition_pref"] = "any"

            hasil_default = server_recommender.recommend(req_data, catalog_df)
            part_lookup = (
                catalog_df.set_index("part_id").to_dict(orient="index")
                if "part_id" in catalog_df.columns
                else {}
            )
            komponen_list = []
            for part_id, qty in hasil_default.get("config", []):
                info = part_lookup.get(part_id, {})
                harga_satuan = info.get("price_idr", 0)
                komponen_list.append(
                    {
                        "category": info.get("category") or info.get("type") or "-",
                        "name": format_catalog_part_name(info, part_id),
                        "qty": qty,
                        "subtotal_idr": (
                            harga_satuan * qty if pd.notna(harga_satuan) else 0
                        ),
                    }
                )
            specs = {
                "form_factor": hasil_default.get("form", "tower"),
                "tier": hasil_default.get("tier", "hemat"),
                "storage_layout": hasil_default.get("storage_desc", ""),
                "total_estimasi_idr": hasil_default.get("total_price_idr", 0),
                "daftar_komponen": komponen_list,
            }
            simulasi.use_case = "file_server (paket awal)"

        total_paket = int(specs.get("total_estimasi_idr", 0))
        if komponen_list:
            daftar_ringkas = "\n".join(
                f"  - {p['category']}: {p['name']} (x{p['qty']})" for p in komponen_list
            )
            if (
                budget_terdeteksi is not None
                and total_paket > 0
                and budget_terdeteksi < total_paket
            ):
                catatan_budget = (
                    f"Catatan Budget: Anggaran klien (Rp{int(budget_terdeteksi):,}) di bawah "
                    f"estimasi paket awal server on-premise pada katalog (Rp{total_paket:,}). "
                    "Jelaskan singkat dan wajar bahwa paket awal katalog mulai dari angka tersebut. "
                    "Tulis nama komponen saja tanpa kode ID internal, tanpa menyebut cloud, dan tanpa penutup panjang."
                )
            else:
                catatan_budget = (
                    "Sebutkan Total Estimasi Paket Awal dan komponen utamanya secara singkat "
                    "(tulis nama komponen saja tanpa kode ID internal, tanpa menyebut cloud, dan tanpa penutup panjang)."
                )

            catalog_context = (
                f"Hasil Simulasi Model Rekomendasi Part Server (Kategori: {simulasi.use_case}):\n"
                f"- Total Estimasi Paket Awal: Rp{total_paket:,}\n"
                f"- Form Factor & Tier: {specs.get('form_factor')} ({specs.get('tier')})\n"
                f"- Layout Storage: {specs.get('storage_layout')}\n"
                f"- Daftar Komponen:\n{daftar_ringkas}\n"
                f"{catatan_budget}"
            )
        else:
            catalog_context = (
                "Fokus layanan IT Solution: server on-premise (CCTV/NVR, NAS, Database/ERP, Web Hosting) "
                "lebih hemat biaya jangka panjang dibanding cloud. Jelaskan singkat tanpa kalimat penutup bertele-tele."
            )

    # Alur 4: Pemesanan & Garansi
    elif intent == "pemesanan_garansi":
        catalog_context = (
            "SOP Resmi: Konsultasi -> MoU -> DP 40%-50% & pelunasan akhir -> "
            "Garansi 1 bulan -> Opsi Technical Support mulai Rp2.000.000/bulan."
        )

    # Alur 5: Produk 3D Printing & Umum -> Ambil dari katalog 3D
    else:
        top_k = 3 if intent == "tanya_produk_3d" else 2
        matched_products = search_3d_catalog(query=user_text, top_k=top_k)
        if matched_products:
            catalog_context = "\n".join(
                f"- {p['title']} (ID: {p['design_id']}, Material: {p['recommended_material']}, "
                f"Estimasi Harga: Rp{int(p['est_price_idr']):,}, Tren: {p['trend_tier']})"
                for p in matched_products
            )
        else:
            catalog_context = (
                "Tidak ditemukan produk spesifik yang cocok di katalog saat ini."
            )

    augmented_context = f"[INTENT TERDETEKSI: {intent}]\n{catalog_context}"
    reply_text = generate_llm_reply(
        user_message=user_text, catalog_context=augmented_context
    )
    return ChatResponse(
        reply=reply_text,
        model_used=LLM_MODEL,
    )


# ==============================================================================
# BLOK 6: ENTRY POINT SERVER
# ==============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
