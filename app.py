"""
Streamlit 웹 앱: 다중 유전자 포화 돌연변이 & 치명도 분석기 (v2)
- mutation_final_v2.py의 분석·시각화 엔진을 웹 인터페이스로 연결
- 실행: streamlit run app.py
"""

from pathlib import Path
import tempfile
import pandas as pd
import streamlit as st

from mutation_final_v2 import (
    BASES,
    DEFAULT_GENES,
    HAS_BIOPYTHON,
    analyze_gene,
    create_fallback_fasta,
    fetch_genes_from_ncbi,
    load_multifasta,
    load_utr_fasta,
    plot_1_gene_comparison,
    plot_2_codon_wobble,
    plot_3_vulnerability_heatmap,
    plot_4_top10_critical,
    self_test,
    setup_korean_font,
    validate_known_variants,
)

st.set_page_config(
    page_title="다중 유전자 돌연변이 & 치명도 분석기",
    page_icon="🧬",
    layout="wide",
)

setup_korean_font()

st.title("🧬 다중 유전자 CDS 포화 돌연변이 & 치명도 분석기")
st.caption(
    "유전자 CDS의 모든 염기 위치에 대해 단일 염기 치환을 시뮬레이션하고, "
    "코돈 단위 치명도·위험 구간 히트맵·ClinVar 질병 변이 검증까지 한 번에 수행합니다."
)


@st.cache_data(show_spinner=False)
def run_full_pipeline(genes_dict: dict, utrs_dict: dict) -> dict:
    """분석 및 4종 그래프·요약 표 생성을 캐싱해 빠르게 표시합니다."""
    all_df = pd.concat(
        [analyze_gene(name, seq, utrs_dict.get(name, "")) for name, seq in genes_dict.items()],
        ignore_index=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="mut_v2_"))
    p1 = tmp_dir / "1_gene_ratio_comparison.png"
    p2 = tmp_dir / "2_codon_position_wobble.png"
    p3 = tmp_dir / "3_vulnerability_heatmap.png"
    p4 = tmp_dir / "4_top10_critical_codons.png"
    clinvar_csv = tmp_dir / "validation_clinvar.csv"

    summary_df = plot_1_gene_comparison(all_df, p1)
    plot_2_codon_wobble(all_df, p2)
    plot_3_vulnerability_heatmap(all_df, p3)
    top10_codons, aa_rank = plot_4_top10_critical(all_df, p4)
    clinvar_df = validate_known_variants(all_df, clinvar_csv)

    stoploss_df = (
        all_df[all_df["mutation_type"] == "Stop-loss"]
        .groupby("gene")
        .agg(orig_len=("orig_len", "first"), mut_len=("mut_len", "max"))
        .assign(extra_aa=lambda d: d["mut_len"] - d["orig_len"])
        .reset_index()
    )

    return {
        "all_df": all_df,
        "summary_df": summary_df,
        "top10_codons": top10_codons,
        "aa_rank": aa_rank,
        "clinvar_df": clinvar_df,
        "stoploss_df": stoploss_df,
        "img_1": p1.read_bytes(),
        "img_2": p2.read_bytes(),
        "img_3": p3.read_bytes(),
        "img_4": p4.read_bytes(),
    }


# --- 사이드바: 서열 입력 ---
with st.sidebar:
    st.header("1. 분석 대상 선택")
    mode = st.radio(
        "입력 방식",
        [
            "NCBI 유전자 자동 분석 (기본 6종)",
            "FASTA 파일 업로드",
            "DNA 서열 직접 입력 (검증용)",
        ],
    )

    if mode == "NCBI 유전자 자동 분석 (기본 6종)":
        gene_text = st.text_input(
            "유전자 이름 (쉼표로 구분)",
            value=", ".join(DEFAULT_GENES),
        )
        use_sample = st.checkbox("오프라인 샘플 FASTA로 테스트", value=False)
        if st.button("분석 실행", type="primary", use_container_width=True):
            target_genes = [g.strip().upper() for g in gene_text.split(",") if g.strip()] or DEFAULT_GENES
            cds_path = Path("genes_cds.fasta")
            utr_path = Path("genes_utr3.fasta")

            if use_sample or not HAS_BIOPYTHON:
                if not HAS_BIOPYTHON:
                    st.warning("Biopython이 없어 오프라인 샘플로 실행합니다.")
                create_fallback_fasta(cds_path)
                utrs = {}
            else:
                with st.spinner("NCBI RefSeq Select에서 CDS 및 3'UTR을 내려받는 중..."):
                    ok = fetch_genes_from_ncbi(target_genes, cds_path, utr_path)
                    if not ok:
                        st.warning("NCBI 연결 실패 -> 오프라인 샘플로 대체합니다.")
                        create_fallback_fasta(cds_path)
                        utrs = {}
                    else:
                        utrs = load_utr_fasta(utr_path)

            st.session_state["genes"] = load_multifasta(cds_path)
            st.session_state["utrs"] = utrs

    elif mode == "FASTA 파일 업로드":
        uploaded = st.file_uploader("multi-FASTA 파일 (.fasta, .fa, .txt)", type=["fasta", "fa", "fna", "txt"])
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".fasta") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            loaded = load_multifasta(tmp_path)
            tmp_path.unlink(missing_ok=True)
            if loaded:
                st.session_state["genes"] = loaded
                st.session_state["utrs"] = {}
                st.success(f"{len(loaded)}개 유전자 로드 완료")
            else:
                st.error("길이가 3의 배수인 유효한 CDS 서열이 없습니다.")

    else:
        custom_name = st.text_input("유전자 이름", value="Test_Seq")
        custom_seq = st.text_area("DNA 서열 (5' -> 3')", value="ATGAAGTAA", height=100)
        if st.button("서열 분석 실행", type="primary", use_container_width=True):
            cleaned = custom_seq.strip().upper()
            if not cleaned or len(cleaned) % 3 != 0 or any(b not in BASES for b in cleaned):
                st.error("길이가 3의 배수인 A/T/G/C 서열만 입력할 수 있습니다.")
            else:
                st.session_state["genes"] = {custom_name.strip() or "Custom_Seq": cleaned}
                st.session_state["utrs"] = {}

# --- 메인 화면 ---
genes_dict = st.session_state.get("genes")
utrs_dict = st.session_state.get("utrs", {})

if not genes_dict:
    st.info("왼쪽 사이드바에서 분석 대상을 고르고 **분석 실행** 버튼을 눌러주세요.")
    st.stop()

with st.spinner("포화 돌연변이 시뮬레이션 및 그래프 생성 중..."):
    res = run_full_pipeline(genes_dict, utrs_dict)

all_df = res["all_df"]
summary_df = res["summary_df"]
clinvar_df = res["clinvar_df"]

# 상단 KPI 카드
c1, c2, c3, c4 = st.columns(4)
c1.metric("분석 유전자 수", f"{len(genes_dict)}개")
c2.metric("총 단일 염기 치환 수", f"{len(all_df):,}건")
c3.metric("전체 평균 치명도", f"{all_df['severity_score'].mean():.1f}점")
if not clinvar_df.empty:
    c4.metric("ClinVar 질병 변이 검증", f"{int(clinvar_df['일치'].sum())}/{len(clinvar_df)} 일치")
else:
    c4.metric("ATGAAGTAA 단위 검증", "27/27 일치" if self_test() else "확인 필요")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 유전자별 비율 & 치명도",
    "🧬 코돈 위치 (Wobble)",
    "🔥 위험 구간 히트맵 & Top 10",
    "✅ 검증 & 상세 조회",
])

with tab1:
    st.image(res["img_1"], use_container_width=True)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    st.download_button(
        "유전자 요약 표(CSV) 다운로드",
        data=summary_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="gene_summary.csv",
        mime="text/csv",
    )

with tab2:
    st.image(res["img_2"], use_container_width=True)
    st.info("코돈 3번째 자리(Wobble)는 아미노산이 바뀌지 않는 침묵(Silent) 돌연변이 비율이 압도적으로 높고, 1·2번째 자리는 대부분 과오·종결 돌연변이로 이어집니다.")

with tab3:
    st.subheader("유전자별 위치 위험도 지도 (히트맵)")
    st.image(res["img_3"], use_container_width=True)
    st.subheader("가장 치명적인 코돈 Top 10 & 아미노산별 평균 치명도")
    st.image(res["img_4"], use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**치명적 코돈 Top 10**")
        st.dataframe(res["top10_codons"], use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**아미노산별 평균 치명도**")
        st.dataframe(res["aa_rank"], use_container_width=True, hide_index=True)

with tab4:
    st.subheader("ClinVar 실제 병원성 변이 분류 검증")
    if not clinvar_df.empty:
        st.dataframe(clinvar_df, use_container_width=True, hide_index=True)
    else:
        st.write("기본 6종 유전자(HBB, KRAS, TP53, CFTR, BRCA1)를 분석하면 ClinVar 검증 결과가 자동으로 표시됩니다.")

    st.subheader("종결소실(Stop-loss) 시 3'UTR 연장 길이")
    st.dataframe(res["stoploss_df"], use_container_width=True, hide_index=True)

    st.subheader("코돈·위치별 변이 상세 검색")
    sel_gene = st.selectbox("유전자 선택", options=list(genes_dict.keys()))
    gdf = all_df[all_df["gene"] == sel_gene]
    max_c = int(gdf["codon_idx"].max())
    c_range = st.slider("코돈 번호 범위", 1, max_c, (1, min(15, max_c)))
    sub = gdf[(gdf["codon_idx"] >= c_range[0]) & (gdf["codon_idx"] <= c_range[1])]
    cols = ["nt_pos", "hgvs_c", "codon_idx", "sub_nt", "wt_codon", "mut_codon", "aa_change", "mutation_type_ko", "mut_len", "len_diff", "severity_score"]
    st.dataframe(sub[cols], use_container_width=True, hide_index=True)
