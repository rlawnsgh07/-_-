"""
중간 제출용 코드: 유전자 이름 입력 -> NCBI 자동 다운로드(FASTA) -> 돌연변이 분석 & 그래프 시각화
- 실행 후 원하는 인간 유전자 이름(예: HBB, INS, TP53)을 타자로 입력하면 NCBI에서 CDS를 자동 수집
- 엔터만 누르면 기존 FASTA 파일(또는 예시 FASTA)로 바로 분석
- 실행 방법: python mutation_fasta_plot.py
"""

from pathlib import Path
from Bio import Entrez, SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import matplotlib.pyplot as plt

Entrez.email = "student@cnu.ac.kr"
FASTA_FILE = "genes.fasta"
OUTPUT_IMAGE = "mutation_graph.png"

BASES = ["A", "T", "G", "C"]
MUT_TYPES = ["Silent", "Missense", "Nonsense", "Start-loss", "Stop-loss"]


def fetch_genes_by_name(gene_list, save_path):
    """입력한 유전자 이름으로 NCBI에서 인간 CDS 서열을 검색해 FASTA 파일로 저장합니다."""
    records = []
    for gene in gene_list:
        gene = gene.strip().upper()
        if not gene:
            continue

        print(f"'{gene}' 유전자 검색 중...")
        query = f"{gene}[Gene Name] AND Homo sapiens[Organism] AND biomol_mrna[PROP] AND refseq[filter]"
        handle = Entrez.esearch(db="nucleotide", term=query, retmax=5)
        search_res = Entrez.read(handle)
        handle.close()

        id_list = search_res.get("IdList", [])
        if not id_list:
            print(f"  -> '{gene}' 검색 결과가 없습니다.")
            continue

        found_cds = False
        for uid in id_list:
            gb_handle = Entrez.efetch(db="nucleotide", id=uid, rettype="gb", retmode="text")
            gb_record = SeqIO.read(gb_handle, "genbank")
            gb_handle.close()

            # 표준 참조 서열(NM_) 우선 선택
            if not gb_record.id.startswith("NM_") and uid != id_list[-1]:
                continue

            for feature in gb_record.features:
                if feature.type == "CDS":
                    cds_seq = feature.extract(gb_record.seq)
                    records.append(SeqRecord(cds_seq, id=gene, description=f"{gb_record.id} {gene} CDS"))
                    print(f"  -> {gene} ({gb_record.id}, {len(cds_seq)}bp) 다운로드 완료")
                    found_cds = True
                    break
            if found_cds:
                break

        if not found_cds:
            print(f"  -> '{gene}'에서 CDS 구간을 찾지 못했습니다.")

    if records:
        SeqIO.write(records, save_path, "fasta")
        print(f"\nFASTA 저장 완료: {save_path} (총 {len(records)}개 유전자)")
        return True
    return False


def create_sample_fasta(filepath):
    """테스트용 FASTA 파일이 없을 때 예시 유전자 2개가 들어있는 파일을 만들어 줍니다."""
    sample = (
        ">Gene_A\n"
        "ATGGCTAGCGAATTCCGTAAGCTGGTGTAA\n"
        ">Gene_B\n"
        "ATGAAGGACGAGCGCGACAAGGAGCACAAGCGGTAA\n"
    )
    Path(filepath).write_text(sample, encoding="utf-8")
    print(f"샘플 FASTA 파일을 생성했습니다: {filepath}")


def analyze_mutations(dna_seq):
    """DNA 서열의 모든 위치에 3가지 염기를 치환해 돌연변이 유형과 단백질 길이를 분석합니다."""
    orig_protein = str(Seq(dna_seq).translate(to_stop=True))
    orig_len = len(orig_protein)
    results = []

    for i in range(len(dna_seq)):
        original_base = dna_seq[i]

        for new_base in BASES:
            if new_base == original_base:
                continue

            new_seq = dna_seq[:i] + new_base + dna_seq[i + 1:]
            mut_protein = str(Seq(new_seq).translate(to_stop=True))

            if new_seq[:3] != "ATG":
                mut_type = "Start-loss"
                p_len = 0
            elif mut_protein == orig_protein:
                mut_type = "Silent"
                p_len = len(mut_protein)
            elif len(mut_protein) < orig_len:
                mut_type = "Nonsense"
                p_len = len(mut_protein)
            elif len(mut_protein) > orig_len:
                mut_type = "Stop-loss"
                p_len = len(mut_protein)
            else:
                mut_type = "Missense"
                p_len = len(mut_protein)

            results.append({
                "pos": i + 1,
                "orig": original_base,
                "new": new_base,
                "mut_type": mut_type,
                "orig_len": orig_len,
                "mut_len": p_len,
            })

    return results


def summarize_gene(results):
    """유전자 1개의 돌연변이 유형별 비율(%)과 평균 단백질 길이를 계산합니다."""
    total = len(results)
    counts = {t: 0 for t in MUT_TYPES}
    for r in results:
        counts[r["mut_type"]] += 1

    ratios = {t: round(counts[t] / total * 100, 2) for t in MUT_TYPES}
    avg_len_ratio = round(sum(r["mut_len"] / r["orig_len"] * 100 for r in results) / total, 2)
    return counts, ratios, avg_len_ratio


def draw_graphs(gene_names, all_ratios, avg_len_ratios, save_path):
    """유전자별 돌연변이 비율 그래프(왼쪽)와 단백질 길이 유지율 그래프(오른쪽)를 저장합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#4C9F70", "#3B7A9E", "#D9534F", "#8E44AD", "#F0AD4E"]

    bottom = [0] * len(gene_names)
    for idx, m_type in enumerate(MUT_TYPES):
        values = [all_ratios[g][m_type] for g in gene_names]
        axes[0].bar(gene_names, values, bottom=bottom, label=m_type, color=colors[idx], edgecolor="black", linewidth=0.5)
        bottom = [b + v for b, v in zip(bottom, values)]

    axes[0].set_title("Mutation Type Ratio by Gene (%)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(title="Type", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    len_vals = [avg_len_ratios[g] for g in gene_names]
    bars = axes[1].bar(gene_names, len_vals, color="#2C5F8A", edgecolor="black", linewidth=0.6)
    axes[1].set_title("Average Retained Protein Length (%)")
    axes[1].set_ylabel("Retained Length (%)")
    axes[1].set_ylim(0, 115)
    for bar, val in zip(bars, len_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{val:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# --- 메인 실행 ---
user_input = input("분석할 유전자 이름을 쉼표(,)로 입력하세요 (예: HBB, INS, TP53 / 엔터 시 기존 파일 사용): ").strip()

if user_input:
    gene_list = [g.strip() for g in user_input.split(",") if g.strip()]
    success = fetch_genes_by_name(gene_list, FASTA_FILE)
    if not success and not Path(FASTA_FILE).exists():
        create_sample_fasta(FASTA_FILE)
elif not Path(FASTA_FILE).exists():
    create_sample_fasta(FASTA_FILE)

gene_names = []
all_ratios = {}
avg_len_ratios = {}

for record in SeqIO.parse(FASTA_FILE, "fasta"):
    gene_id = record.id
    dna_seq = str(record.seq).strip().upper()

    if len(dna_seq) % 3 != 0:
        print(f"[건너뜀] {gene_id}: 서열 길이가 3의 배수가 아닙니다.")
        continue

    results = analyze_mutations(dna_seq)
    counts, ratios, avg_len_ratio = summarize_gene(results)

    gene_names.append(gene_id)
    all_ratios[gene_id] = ratios
    avg_len_ratios[gene_id] = avg_len_ratio

    print(f"\n=== {gene_id} (총 {len(dna_seq)}bp, 변이 {len(results)}건) ===")
    for t in MUT_TYPES:
        print(f"  - {t:10s}: {counts[t]:3d}건 ({ratios[t]:5.1f}%)")
    print(f"  - 평균 단백질 길이 유지율: {avg_len_ratio:.1f}%")

if gene_names:
    draw_graphs(gene_names, all_ratios, avg_len_ratios, OUTPUT_IMAGE)
    print(f"\n그래프 저장 완료 -> {OUTPUT_IMAGE}")