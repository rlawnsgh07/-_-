"""
최종 과제용 코드 (v3.5): 다중 유전자 포화 돌연변이 분석, ClinVar 실시간 검증 및 한국어 시각화 파이프라인
- 기본 대상 유전자: INS, HBB, KRAS, TP53, CFTR, BRCA1 (원하는 유전자 직접 입력도 가능)
- 단독 실행: python mutation_final_v3.py
"""

import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

try:
    from Bio import Entrez, SeqIO
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

Entrez_EMAIL = "student@cnu.ac.kr"
DEFAULT_GENES = ["INS", "HBB", "KRAS", "TP53", "CFTR", "BRCA1"]
FASTA_FILE = Path("genes_cds.fasta")
UTR_FILE = Path("genes_utr3.fasta")
OUT_DIR = Path("results")

BASES = ("A", "T", "G", "C")
MUT_TYPES = ["Silent", "Missense", "Nonsense", "Start-loss", "Stop-loss"]
MUT_LABELS_KO = {
    "Silent": "침묵 (Silent)",
    "Missense": "과오 (Missense)",
    "Nonsense": "종결 (Nonsense)",
    "Start-loss": "시작소실",
    "Stop-loss": "종결소실",
}

AA_FULL_NAME = {
    "W": "트립토판 (Trp, W)",
    "C": "시스테인 (Cys, C)",
    "Y": "타이로신 (Tyr, Y)",
    "Q": "글루타민 (Gln, Q)",
    "K": "라이신 (Lys, K)",
    "E": "글루탐산 (Glu, E)",
    "H": "히스티딘 (His, H)",
    "D": "아스파르트산 (Asp, D)",
    "R": "아르지닌 (Arg, R)",
    "G": "글라이신 (Gly, G)",
    "P": "프롤린 (Pro, P)",
    "N": "아스파라긴 (Asn, N)",
    "S": "세린 (Ser, S)",
    "F": "페닐알라닌 (Phe, F)",
    "M": "메티오닌 (Met, M)",
    "A": "알라닌 (Ala, A)",
    "L": "류신 (Leu, L)",
    "I": "아이소류신 (Ile, I)",
    "T": "트레오닌 (Thr, T)",
    "V": "발린 (Val, V)",
}

AA_KO_SHORT = {k: v.split(" (")[0] for k, v in AA_FULL_NAME.items()}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "TER": "*", "STP": "*",
}

# 대표 ClinVar 병원성(Pathogenic) 벤치마크 변이 (오프라인/히트맵 마커용)
KNOWN_CLINVAR_PATHOGENIC = [
    {"gene": "INS", "hgvs_c": "c.287G>A", "aa_change": "C96Y", "disease": "신생아 당뇨병 (PNDM)", "clinvar_sig": "Pathogenic"},
    {"gene": "HBB", "hgvs_c": "c.20A>T", "aa_change": "E7V", "disease": "겸상적혈구빈혈", "clinvar_sig": "Pathogenic"},
    {"gene": "KRAS", "hgvs_c": "c.35G>A", "aa_change": "G12D", "disease": "췌장암·대장암 드라이버", "clinvar_sig": "Pathogenic"},
    {"gene": "TP53", "hgvs_c": "c.524G>A", "aa_change": "R175H", "disease": "리-프라우메니 증후군 / 다수 암종", "clinvar_sig": "Pathogenic"},
    {"gene": "CFTR", "hgvs_c": "c.1624G>T", "aa_change": "G542*", "disease": "낭포성 섬유증 (Cystic Fibrosis)", "clinvar_sig": "Pathogenic"},
    {"gene": "BRCA1", "hgvs_c": "c.4327C>T", "aa_change": "R1443*", "disease": "유전성 유방암·난소암 증후군", "clinvar_sig": "Pathogenic"},
]


def setup_korean_font() -> None:
    """운영체제/서버에 설치된 한글 폰트를 자동으로 찾아 Matplotlib에 적용합니다."""
    import subprocess

    preferred = [
        "Malgun Gothic",
        "AppleGothic",
        "NanumGothic",
        "NanumBarunGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "UnDotum",
        "Baekmuk Gulim",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return

    nanum_paths = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    ]
    for np_path in nanum_paths:
        if Path(np_path).exists():
            font_manager.fontManager.addfont(np_path)
            prop = font_manager.FontProperties(fname=np_path)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return

    try:
        font_path = subprocess.check_output(
            ["fc-match", "-f", "%{file}", ":lang=ko"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if font_path and Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return
    except Exception:
        pass

    for f in font_manager.fontManager.ttflist:
        fname_lower = f.fname.lower()
        if any(k in fname_lower for k in ("nanum", "malgun", "cjk", "gulim", "dotum")):
            plt.rcParams["font.family"] = f.name
            plt.rcParams["axes.unicode_minus"] = False
            return

    plt.rcParams["axes.unicode_minus"] = False


CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_GROUP = {
    "A": "Nonpolar", "V": "Nonpolar", "L": "Nonpolar", "I": "Nonpolar",
    "M": "Nonpolar", "F": "Nonpolar", "W": "Nonpolar",
    "S": "Polar", "T": "Polar", "N": "Polar", "Q": "Polar", "Y": "Polar",
    "K": "Positive", "R": "Positive", "H": "Positive",
    "D": "Negative", "E": "Negative",
    "C": "Special", "G": "Special", "P": "Special",
}

BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62 = {
    (a1, a2): BLOSUM62_ROWS[i][j]
    for i, a1 in enumerate(BLOSUM62_ORDER)
    for j, a2 in enumerate(BLOSUM62_ORDER)
}


def translate_cds(dna_seq: str, to_stop: bool = True) -> str:
    """Biopython(미설치 시 표준 코돈표)으로 DNA 서열을 단백질로 번역합니다."""
    if HAS_BIOPYTHON:
        return str(Seq(dna_seq).translate(to_stop=to_stop))
    aa_list = []
    for i in range(0, len(dna_seq), 3):
        aa = CODON_TABLE[dna_seq[i:i + 3]]
        if to_stop and aa == "*":
            break
        aa_list.append(aa)
    return "".join(aa_list)


def fetch_genes_from_ncbi(gene_list: List[str], save_path: Path, utr_path: Path) -> bool:
    """유전자당 대표 전사체(RefSeq Select) 1개만 받아 CDS와 3'UTR을 각각 저장합니다."""
    if not HAS_BIOPYTHON:
        return False

    Entrez.email = Entrez_EMAIL
    cds_records, utr_records = [], []
    for gene in gene_list:
        gene = gene.strip().upper()
        if not gene:
            continue
        print(f"NCBI에서 '{gene}' 검색 중...")
        try:
            query = (f"{gene}[Gene Name] AND Homo sapiens[Organism] "
                     f"AND biomol_mrna[PROP] AND refseq_select[filter]")
            handle = Entrez.esearch(db="nucleotide", term=query, retmax=1)
            id_list = Entrez.read(handle).get("IdList", [])
            handle.close()
            time.sleep(0.35)
            if not id_list:
                print(f"  -> '{gene}' 검색 결과 없음")
                continue

            gb_handle = Entrez.efetch(db="nucleotide", id=id_list[0], rettype="gb", retmode="text")
            gb_record = SeqIO.read(gb_handle, "genbank")
            gb_handle.close()
            time.sleep(0.35)
        except Exception as exc:
            print(f"  -> '{gene}' 다운로드 실패: {exc}")
            continue

        cds_feat = next((f for f in gb_record.features if f.type == "CDS"), None)
        if cds_feat is None:
            print(f"  -> '{gene}' CDS 구간 없음")
            continue
        cds_seq = cds_feat.extract(gb_record.seq)
        utr3 = gb_record.seq[int(cds_feat.location.end):]
        cds_records.append(SeqRecord(cds_seq, id=gene, description=f"{gb_record.id} {gene} CDS"))
        utr_records.append(SeqRecord(utr3, id=gene, description=f"{gb_record.id} {gene} 3UTR"))
        print(f"  -> {gene} ({gb_record.id}, CDS {len(cds_seq)} bp, 3'UTR {len(utr3)} bp) 완료")

    if cds_records:
        SeqIO.write(cds_records, str(save_path), "fasta")
        SeqIO.write(utr_records, str(utr_path), "fasta")
        print(f"FASTA 저장 완료: {save_path} ({len(cds_records)}개 유전자)")
        return True
    return False


def create_fallback_fasta(save_path: Path) -> None:
    """오프라인 테스트용 샘플 4종 FASTA 파일을 생성합니다."""
    sample = (
        ">Sample_INS_like\n"
        "ATGGCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGAC"
        "CCAGCCGCAGCCTTTGTGAACCAACACCTGTGCGGCTCACACCTGGTGGAAGCTCTCTAC"
        "CTAGTGTGCGGGGAACGAGGCTTCTTCTACACACCCAAGACCCGCCGGGAGGCAGAGGAC"
        "CTGCAGGTGGGGTAG\n"
        ">Sample_HBB_like\n"
        "ATGGTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAAC"
        "GTGGATGAAGTTGGTGGTGAGGCCCTGGGCAGGCTGCTGGTGGTCTACCCTTGGACCCAG"
        "AGGTTCTTTGAGTCCTTTGGGGATCTGTCCACTCCTGATGCTGTTATGGGCAACCCTAAG"
        "GTGAAGGCTCATGGCAAGAAAGTGCTCGGTGCCTTTAGTGATGGCCTGGCTCACCTGGAC"
        "AACCTCAAGGGCACCTTTGCCACACTGAGTGAGCTGCACTGTGACAAGCTGCACGTGGAT"
        "CCTGAGAACTTCAGGCTCCTGGGCAACGTGCTGGTCTGTGTGCTGGCCCATCACTTTGGC"
        "AAAGAATTCACCCCACCAGTGCAGGCTGCCTATCAGAAAGTGGTGGCTGGTGTGGCTAAT"
        "GCCCTGGCCCACAAGTATCACTAA\n"
        ">Sample_KRAS_like\n"
        "ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACG"
        "ATACAGCTAATTCAGAATCATTTTGTGGACGAATATGATCCAACAATAGAGGATTCCTAC"
        "AGGAAGCAAGTAGTAATTGATGGAGAAACCTGTCTCTTGGATATTCTCGACACAGCAGGT"
        "CAAGAGGAGTACAGTGCAATGAGGGACCAGTACATGAGGACTGGGGAGGGCTTTCTTTGT"
        "GTATTTGCCATAAATAATACTAAATCATTTGAAGATATTCACCATTATAGATAA\n"
        ">Sample_TP53_like\n"
        "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAG"
        "ACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGG"
        "ATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAG"
        "ATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTA"
        "CACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGA"
        "AAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGT"
        "CTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCT"
        "GCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGG"
        "CCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGA\n"
    )
    save_path.write_text(sample, encoding="utf-8")
    print(f"[안내] 오프라인 샘플 FASTA 생성: {save_path}")


def load_multifasta(fasta_path: Path) -> Dict[str, str]:
    """FASTA 파일을 읽어 유효한 CDS(3의 배수, A/T/G/C만 포함) 딕셔너리로 반환합니다."""
    genes: Dict[str, str] = {}
    if HAS_BIOPYTHON:
        for rec in SeqIO.parse(str(fasta_path), "fasta"):
            genes[rec.id] = str(rec.seq).strip().upper()
    else:
        cur_id: Optional[str] = None
        buf: List[str] = []
        for line in fasta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    genes[cur_id] = "".join(buf)
                cur_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.upper())
        if cur_id is not None:
            genes[cur_id] = "".join(buf)

    valid: Dict[str, str] = {}
    for name, seq in genes.items():
        if len(seq) % 3 != 0 or any(b not in BASES for b in seq):
            print(f"[건너뜀] {name}: 서열 길이가 3의 배수가 아니거나 A/T/G/C 외 염기 포함")
            continue
        valid[name] = seq
    return valid


def compute_severity_score(
    mut_type: str,
    wt_aa: str,
    mut_aa: str,
    orig_len: int,
    mut_len: int,
) -> Tuple[float, Optional[int], bool]:
    """기능적 치명도 점수(0~100점)를 계산합니다."""
    if mut_type == "Silent":
        return 0.0, None, False
    if mut_type == "Start-loss":
        return 100.0, None, True
    if mut_type == "Nonsense":
        loss_ratio = max(0.0, (orig_len - mut_len) / orig_len)
        return round(65.0 + 35.0 * loss_ratio, 2), None, True
    if mut_type == "Stop-loss":
        extra = max(0, mut_len - orig_len)
        return round(50.0 + 15.0 * min(extra, 50) / 50, 2), None, True

    blosum = BLOSUM62.get((wt_aa, mut_aa), 0)
    blosum_penalty = max(0.0, (4 - blosum) / 8.0) * 45.0
    prop_changed = AA_GROUP.get(wt_aa) != AA_GROUP.get(mut_aa)
    prop_penalty = 15.0 if prop_changed else 0.0
    return min(60.0, round(blosum_penalty + prop_penalty, 2)), blosum, prop_changed


def classify_mutation(dna_seq: str, utr3: str, i: int, new_base: str) -> Tuple[str, int, str]:
    """바뀐 코돈 하나만 보고 돌연변이 유형과 변이 단백질 길이를 판정합니다."""
    n_codons = len(dna_seq) // 3
    orig_len = n_codons - 1
    c, off = divmod(i, 3)
    wt_codon = dna_seq[c * 3:c * 3 + 3]
    mut_codon = wt_codon[:off] + new_base + wt_codon[off + 1:]

    if c == 0:
        next_atg = next((k for k in range(1, n_codons) if dna_seq[k * 3:k * 3 + 3] == "ATG"), None)
        if next_atg is None:
            return "Start-loss", 0, "하류 ATG 없음"
        return "Start-loss", orig_len - next_atg, f"{next_atg + 1}번 코돈 ATG에서 재시작 가정"

    if c == n_codons - 1:
        if CODON_TABLE[mut_codon] == "*":
            return "Silent", orig_len, ""
        readthrough = dna_seq[:-3] + mut_codon + utr3
        readthrough = readthrough[:len(readthrough) // 3 * 3]
        mut_len = len(translate_cds(readthrough, to_stop=True))
        note = "3'UTR 안에 종결 코돈 없음" if mut_len * 3 + 3 > len(readthrough) else ""
        if not utr3:
            note = "3'UTR 정보 없음(연장 길이 과소평가)"
        return "Stop-loss", mut_len, note

    if CODON_TABLE[mut_codon] == "*":
        return "Nonsense", c, ""
    if CODON_TABLE[mut_codon] == CODON_TABLE[wt_codon]:
        return "Silent", orig_len, ""
    return "Missense", orig_len, ""


def analyze_gene(gene_name: str, dna_seq: str, utr3: str = "") -> pd.DataFrame:
    """단일 유전자 CDS의 전 위치(1~L)에 대해 3종 치환을 시뮬레이션합니다."""
    orig_len = len(dna_seq) // 3 - 1
    rows = []
    for i in range(len(dna_seq)):
        orig_base = dna_seq[i]
        codon_idx = i // 3
        codon_pos = (i % 3) + 1
        wt_codon = dna_seq[codon_idx * 3:(codon_idx + 1) * 3]
        wt_aa = CODON_TABLE[wt_codon]

        for new_base in BASES:
            if new_base == orig_base:
                continue
            mut_codon = wt_codon[:codon_pos - 1] + new_base + wt_codon[codon_pos:]
            mut_aa = CODON_TABLE[mut_codon]
            mut_type, p_len, note = classify_mutation(dna_seq, utr3, i, new_base)
            severity, blosum, prop_changed = compute_severity_score(
                mut_type, wt_aa, mut_aa, orig_len, p_len
            )
            rows.append({
                "gene": gene_name,
                "nt_pos": i + 1,
                "hgvs_c": f"c.{i + 1}{orig_base}>{new_base}",
                "codon_idx": codon_idx + 1,
                "codon_pos": codon_pos,
                "orig_base": orig_base,
                "new_base": new_base,
                "sub_nt": f"{orig_base}->{new_base}",
                "wt_codon": wt_codon,
                "mut_codon": mut_codon,
                "aa_change": f"{wt_aa}{codon_idx + 1}{mut_aa}",
                "mutation_type": mut_type,
                "mutation_type_ko": MUT_LABELS_KO[mut_type],
                "orig_len": orig_len,
                "mut_len": p_len,
                "len_diff": p_len - orig_len,
                "blosum62": blosum,
                "prop_changed": prop_changed,
                "severity_score": severity,
                "note": note,
            })
    return pd.DataFrame(rows)


def _parse_clinvar_title(title: str) -> Tuple[Optional[str], Optional[str]]:
    """ClinVar 변이 제목에서 c.123A>G 표기와 p.Arg175His(-> R175H) 표기를 추출합니다."""
    hgvs_c = None
    aa_short = None

    m_c = re.search(r"c\.(\d+)([ACGT])>([ACGT])", title)
    if m_c:
        hgvs_c = f"c.{m_c.group(1)}{m_c.group(2)}>{m_c.group(3)}"

    m_p = re.search(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", title)
    if m_p:
        aa1 = AA3_TO_1.get(m_p.group(1).upper())
        aa2 = "*" if m_p.group(3) == "*" else AA3_TO_1.get(m_p.group(3).upper())
        if aa1 and aa2:
            aa_short = f"{aa1}{m_p.group(2)}{aa2}"

    return hgvs_c, aa_short


def fetch_clinvar_validation(all_df: pd.DataFrame, max_per_group: int = 80) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    실시간 NCBI ClinVar API에서 Pathogenic 및 Benign 단일 염기 변이를 조회해
    우리 알고리즘의 치명도 점수와 교차 검증합니다.
    실패 시 대표 병원성 변이 벤치마크로 자동 대체(Fallback)합니다.
    """
    genes = list(all_df["gene"].unique())

    # 1. 대표 병원성 변이 벤치마크 매칭 (항상 수행)
    bench_rows = []
    for item in KNOWN_CLINVAR_PATHOGENIC:
        g = item["gene"]
        if g not in genes:
            continue
        gdf = all_df[all_df["gene"] == g]
        matched = gdf[gdf["hgvs_c"] == item["hgvs_c"]]
        if matched.empty:
            matched = gdf[gdf["aa_change"] == item["aa_change"]]
        if not matched.empty:
            row = matched.iloc[0]
            pct_rank = (gdf["severity_score"] <= row["severity_score"]).mean() * 100
            bench_rows.append({
                "유전자": g,
                "변이 (HGVS)": row["hgvs_c"],
                "아미노산 변화": row["aa_change"],
                "돌연변이 유형": row["mutation_type_ko"],
                "예측 치명도(점)": float(row["severity_score"]),
                "유전자 내 상위 백분위": f"상위 {100 - pct_rank:.1f}%",
                "ClinVar 임상 판정": item["clinvar_sig"],
                "관련 질환": item["disease"],
                "codon_idx": int(row["codon_idx"]),
                "new_base": row["new_base"],
            })
    bench_df = pd.DataFrame(bench_rows)

    if max_per_group <= 0:
        return pd.DataFrame(), bench_df, "대표 병원성 변이 벤치마크 검증 모드"

    # 2. 실시간 NCBI ClinVar API 조회 (Pathogenic vs Benign 대조)
    if not HAS_BIOPYTHON:
        return pd.DataFrame(), bench_df, "Biopython 미설치로 대표 벤치마크 모드 사용"

    Entrez.email = Entrez_EMAIL
    live_records = []
    groups = [
        ("Pathogenic (병원성)", '"clinsig pathogenic"[Properties]'),
        ("Benign (양성)", '"clinsig benign"[Properties]'),
    ]

    try:
        for gene in genes:
            gdf = all_df[all_df["gene"] == gene]
            if gdf.empty:
                continue
            by_c = gdf.set_index("hgvs_c")
            by_aa = gdf.drop_duplicates("aa_change").set_index("aa_change")

            for label, prop_filter in groups:
                query = f"{gene}[Gene Name] AND single_nucleotide_variant[Variant Type] AND {prop_filter}"
                h_search = Entrez.esearch(db="clinvar", term=query, retmax=max_per_group)
                id_list = Entrez.read(h_search).get("IdList", [])
                h_search.close()
                time.sleep(0.35)
                if not id_list:
                    continue

                h_sum = Entrez.esummary(db="clinvar", id=",".join(id_list[:max_per_group]))
                summary_data = Entrez.read(h_sum)
                h_sum.close()
                time.sleep(0.35)

                doc_list = summary_data.get("DocumentSummarySet", {}).get("DocumentSummary", [])
                seen_keys = set()
                for doc in doc_list:
                    title = str(doc.get("title", ""))
                    hgvs_c, aa_short = _parse_clinvar_title(title)
                    matched_row = None
                    if hgvs_c and hgvs_c in by_c.index:
                        matched_row = by_c.loc[hgvs_c]
                        if isinstance(matched_row, pd.DataFrame):
                            matched_row = matched_row.iloc[0]
                    elif aa_short and aa_short in by_aa.index:
                        matched_row = by_aa.loc[aa_short]

                    if matched_row is not None:
                        uniq_key = (gene, matched_row["hgvs_c"], label)
                        if uniq_key in seen_keys:
                            continue
                        seen_keys.add(uniq_key)
                        live_records.append({
                            "유전자": gene,
                            "ClinVar 그룹": label,
                            "변이 (HGVS)": matched_row["hgvs_c"],
                            "아미노산 변화": matched_row["aa_change"],
                            "돌연변이 유형": matched_row["mutation_type_ko"],
                            "예측 치명도(점)": float(matched_row["severity_score"]),
                            "ClinVar 원문": title[:60],
                        })

        live_df = pd.DataFrame(live_records)
        if not live_df.empty:
            return live_df, bench_df, f"NCBI ClinVar 실시간 매칭 완료 (총 {len(live_df)}건 검증)"
        return pd.DataFrame(), bench_df, "NCBI ClinVar 매칭 변이 0건 -> 대표 벤치마크 사용"
    except Exception as exc:
        return pd.DataFrame(), bench_df, f"NCBI ClinVar 연결 지연({exc}) -> 대표 벤치마크 자동 전환"


def self_test() -> bool:
    """단위 검증: 캠벨 9자리 서열(ATGAAGTAA)에서 기존 방식(서열 전체 번역)과 결과 비교."""
    test = "ATGAAGTAA"
    orig = translate_cds(test, to_stop=True)
    match = 0
    for i in range(len(test)):
        for nb in BASES:
            if nb == test[i]:
                continue
            new = test[:i] + nb + test[i + 1:]
            p = translate_cds(new, to_stop=True)
            if new[:3] != "ATG":
                old_type = "Start-loss"
            elif p == orig:
                old_type = "Silent"
            elif len(p) < len(orig):
                old_type = "Nonsense"
            elif len(p) > len(orig):
                old_type = "Stop-loss"
            else:
                old_type = "Missense"
            match += old_type == classify_mutation(test, "", i, nb)[0]
    print(f"[단위 검증] ATGAAGTAA 27개 변이: 기존 방식과 {match}/27 일치")
    return match == 27


def plot_1_gene_comparison(all_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """1) 유전자별 돌연변이 유형 비율 및 평균 치명도 비교 그래프."""
    counts = pd.crosstab(all_df["gene"], all_df["mutation_type"]).reindex(columns=MUT_TYPES, fill_value=0)
    totals = counts.sum(axis=1)
    pcts = counts.div(totals, axis=0) * 100

    summary = pd.DataFrame(index=counts.index)
    summary["Length_bp"] = (totals // 3).astype(int)
    summary["Total_Variants"] = totals
    for t in MUT_TYPES:
        summary[f"{t}_Pct(%)"] = pcts[t].round(2)
    summary["Mean_Severity"] = all_df.groupby("gene")["severity_score"].mean().round(2)
    summary = summary.reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    colors = {
        "Silent": "#2ca02c",
        "Missense": "#1f77b4",
        "Nonsense": "#d62728",
        "Start-loss": "#9467bd",
        "Stop-loss": "#ff7f0e",
    }

    genes = summary["gene"].tolist()
    bottom = np.zeros(len(genes))
    for t in MUT_TYPES:
        vals = summary[f"{t}_Pct(%)"].values
        bars = axes[0].bar(
            genes, vals, bottom=bottom, label=MUT_LABELS_KO[t],
            color=colors[t], edgecolor="white", linewidth=0.8, width=0.55
        )
        for idx, (bar, v) in enumerate(zip(bars, vals)):
            if v >= 4.0:
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[idx] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.5,
                    fontweight="bold",
                )
        bottom += vals

    axes[0].set_title("유전자별 돌연변이 유형 비율 (%)", fontsize=12.5, fontweight="bold", pad=10)
    axes[0].set_ylabel("비율 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].legend(title="돌연변이 유형", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)

    sev_vals = summary["Mean_Severity"].values
    bars2 = axes[1].bar(genes, sev_vals, color="#0f3d5e", edgecolor="white", linewidth=0.8, width=0.5)
    axes[1].set_title("유전자별 평균 기능적 치명도 점수", fontsize=12.5, fontweight="bold", pad=10)
    axes[1].set_ylabel("평균 치명도 점수 (0~100점)")
    axes[1].set_ylim(0, max(sev_vals) * 1.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].tick_params(axis="x", rotation=12)
    for bar, val in zip(bars2, sev_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{val:.1f}점", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    return summary


def plot_2_codon_wobble(all_df: pd.DataFrame, out_path: Path) -> None:
    """2) 코돈 내 위치(1·2·3번째 염기)별 돌연변이 유형 비율."""
    pos_ct = pd.crosstab(all_df["codon_pos"], all_df["mutation_type"]).reindex(columns=MUT_TYPES, fill_value=0)
    pos_pct = pos_ct.div(pos_ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    colors = ["#2ca02c", "#1f77b4", "#d62728", "#9467bd", "#ff7f0e"]
    labels = ["1번째 염기", "2번째 염기", "3번째 염기 (축퇴성)"]
    bottom = np.zeros(3)

    for idx, t in enumerate(MUT_TYPES):
        vals = pos_pct[t].values
        bars = ax.bar(labels, vals, bottom=bottom, label=MUT_LABELS_KO[t], color=colors[idx], edgecolor="white", linewidth=0.8, width=0.48)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            if v >= 4.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[i] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom += vals

    ax.set_title("코돈 내 염기 위치별 돌연변이 유형 비율 (전체 유전자 통합)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_ylabel("비율 (%)")
    ax.set_ylim(0, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="돌연변이 유형", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_3_vulnerability_heatmap(
    all_df: pd.DataFrame,
    out_path: Path,
    clinvar_markers: Optional[pd.DataFrame] = None,
) -> None:
    """3) 유전자별 위치 위험도 히트맵 + ClinVar 대표 병원성 변이 마커(★)."""
    genes = list(all_df["gene"].unique())
    n_genes = len(genes)
    cmap = LinearSegmentedColormap.from_list("sev_cmap", ["#d1fae5", "#fde047", "#f97316", "#b91c1c"])

    fig, axes = plt.subplots(n_genes, 1, figsize=(13, 2.2 * n_genes + 1.0), squeeze=False)
    base_to_y = {b: i for i, b in enumerate(BASES)}

    im = None
    for idx, gene_name in enumerate(genes):
        ax = axes[idx, 0]
        gdf = all_df[all_df["gene"] == gene_name]
        pivot = gdf.pivot_table(
            index="new_base",
            columns="codon_idx",
            values="severity_score",
            aggfunc="max",
            fill_value=0.0,
        ).reindex(index=list(BASES))

        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest",
                       extent=(0.5, pivot.shape[1] + 0.5, len(BASES) - 0.5, -0.5))
        ax.set_yticks(range(len(BASES)))
        ax.set_yticklabels([f"→{b}" for b in BASES], fontweight="bold")
        ax.set_title(f"{gene_name} (총 {pivot.shape[1]}개 코돈)", fontsize=11, fontweight="bold", loc="right")
        ax.set_ylabel("치환 후 염기")

        if clinvar_markers is not None and not clinvar_markers.empty:
            sub_m = clinvar_markers[clinvar_markers["유전자"] == gene_name]
            for _, mrow in sub_m.iterrows():
                cx = float(mrow["codon_idx"])
                cy = float(base_to_y.get(mrow["new_base"], 0))
                ax.scatter([cx], [cy], marker="*", s=220, color="#111827", edgecolor="white", linewidth=0.9, zorder=5)
                ax.annotate(
                    f"ClinVar {mrow['아미노산 변화']} ({mrow['예측 치명도(점)']:.0f}점)",
                    xy=(cx, cy),
                    xytext=(8, -8),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#111827",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#111827", alpha=0.9),
                    zorder=6,
                )

        if idx == n_genes - 1:
            ax.set_xlabel("코돈 번호 (5' → 3' 방향)")

    fig.suptitle(
        "유전자별 위치 위험도 지도 & ClinVar 대표 병원성 변이 위치 (★)\n"
        "(각 칸 = 해당 코돈의 1·2·3번째 자리 중 하나가 그 염기로 바뀌었을 때의 최대 치명도)",
        fontsize=12, fontweight="bold", x=0.47, y=0.985,
    )
    fig.subplots_adjust(right=0.91, hspace=0.65, top=0.91)
    cbar_ax = fig.add_axes([0.93, 0.15, 0.018, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("최대 치명도 점수 (0=침묵, 100=치명적)", fontsize=10)

    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_4_top10_critical(all_df: pd.DataFrame, out_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """4) 가장 치명적인 코돈(위치) Top 10 (좌) & 원래 아미노산별 평균 치명도 (우)."""
    last_codon = all_df.groupby("gene")["codon_idx"].transform("max")
    inner = all_df[(all_df["codon_idx"] > 1) & (all_df["codon_idx"] < last_codon)].copy()
    inner["wt_aa"] = inner["aa_change"].str[0]

    codon_rank = (
        inner.groupby(["gene", "codon_idx", "wt_codon", "wt_aa"])
        .agg(
            mean_severity=("severity_score", "mean"),
            n_nonsense=("mutation_type", lambda s: int((s == "Nonsense").sum())),
            n_silent=("mutation_type", lambda s: int((s == "Silent").sum())),
        )
        .reset_index()
        .sort_values(["mean_severity", "n_nonsense", "gene", "codon_idx"], ascending=[False, False, True, True])
    )
    codon_rank["mean_severity"] = codon_rank["mean_severity"].round(2)
    codon_rank["aa_ko"] = codon_rank["wt_aa"].map(lambda a: f"{AA_KO_SHORT.get(a, a)} ({a})")
    top10_codons = codon_rank.head(10).copy()

    aa_rank = (
        inner.groupby("wt_aa")
        .agg(mean_severity=("severity_score", "mean"), n_codons=("codon_idx", "size"))
        .reset_index()
        .sort_values("mean_severity", ascending=False)
    )
    aa_rank["n_codons"] = (aa_rank["n_codons"] // 9).astype(int)
    aa_rank["mean_severity"] = aa_rank["mean_severity"].round(2)
    aa_rank["aa_label"] = aa_rank["wt_aa"].map(lambda a: AA_FULL_NAME.get(a, a))

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), gridspec_kw={"width_ratios": [1.25, 1]})

    t1 = top10_codons.iloc[::-1].copy()
    t1["label"] = (
        t1["gene"] + " " + t1["codon_idx"].astype(str) + "번 코돈  |  "
        + t1["wt_aa"].map(lambda a: AA_KO_SHORT.get(a, a)) + "(" + t1["wt_codon"] + ") · 치환 9종 중 조기종결 "
        + t1["n_nonsense"].astype(str) + "건"
    )
    c1 = ["#b91c1c" if n >= 2 else "#f97316" for n in t1["n_nonsense"]]
    b1 = axes[0].barh(t1["label"], t1["mean_severity"], color=c1, edgecolor="white", linewidth=0.7, height=0.62)
    axes[0].set_title(
        "가장 치명적인 위치(코돈) Top 10\n(코돈 1개당 가능한 9가지 염기 치환의 평균 치명도 · 개시/종결 코돈 제외)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    axes[0].set_xlabel("평균 치명도 점수 (0~100점)", fontsize=10.5)
    axes[0].set_xlim(0, max(t1["mean_severity"]) * 1.18)
    axes[0].tick_params(axis="y", labelsize=9.5)
    for bar, score in zip(b1, t1["mean_severity"]):
        axes[0].text(
            bar.get_width() + 0.7, bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}점", va="center", fontsize=9.5, fontweight="bold",
        )

    a1 = aa_rank.iloc[::-1].copy()
    colors = ["#b91c1c" if aa == "W" else "#0f3d5e" for aa in a1["wt_aa"]]
    b2 = axes[1].barh(a1["aa_label"], a1["mean_severity"], color=colors, edgecolor="white", linewidth=0.6, height=0.68)
    axes[1].set_title(
        "원래 아미노산별 평균 치명도 (20종)\n(해당 아미노산 코돈에 점 돌연변이가 발생했을 때의 평균 점수)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    axes[1].set_xlabel("평균 치명도 점수 (0~100점)", fontsize=10.5)
    axes[1].set_xlim(0, a1["mean_severity"].max() * 1.18)
    axes[1].tick_params(axis="y", labelsize=9.5)
    for bar, score in zip(b2, a1["mean_severity"]):
        axes[1].text(
            bar.get_width() + 0.7, bar.get_y() + bar.get_height() / 2,
            f"{score:.1f}점", va="center", fontsize=9, fontweight="bold" if score >= 50 else "normal",
        )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    plt.tight_layout(w_pad=3.2)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()

    top10_display = top10_codons[["gene", "codon_idx", "aa_ko", "wt_codon", "n_nonsense", "n_silent", "mean_severity"]].rename(
        columns={
            "gene": "유전자",
            "codon_idx": "코돈 번호",
            "aa_ko": "원래 아미노산",
            "wt_codon": "코돈 염기",
            "n_nonsense": "조기종결 변이 수(/9)",
            "n_silent": "침묵 변이 수(/9)",
            "mean_severity": "평균 치명도(점)",
        }
    )
    aa_display = aa_rank[["aa_label", "n_codons", "mean_severity"]].rename(
        columns={
            "aa_label": "아미노산 (약어)",
            "n_codons": "분석된 코돈 수",
            "mean_severity": "평균 치명도(점)",
        }
    )
    return top10_display, aa_display


def plot_5_clinvar_validation(
    live_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """5) ClinVar 임상 변이 검증 그래프 (Pathogenic vs Benign 분포 비교 & 대표 병원성 변이 점수)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

    if not live_df.empty and live_df["ClinVar 그룹"].nunique() >= 1:
        groups = ["Benign (양성)", "Pathogenic (병원성)"]
        data_by_g = [
            live_df[live_df["ClinVar 그룹"] == g]["예측 치명도(점)"].values
            for g in groups
        ]
        valid_groups = [g for g, d in zip(groups, data_by_g) if len(d) > 0]
        valid_data = [d for d in data_by_g if len(d) > 0]

        bp = axes[0].boxplot(
            valid_data,
            labels=[f"{g}\n(n={len(d)}건)" for g, d in zip(valid_groups, valid_data)],
            patch_artist=True,
            widths=0.42,
            medianprops=dict(color="#111827", linewidth=2),
        )
        box_colors = ["#10b981" if "Benign" in g else "#dc2626" for g in valid_groups]
        for patch, c in zip(bp["boxes"], box_colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)

        for idx, d in enumerate(valid_data, start=1):
            mean_v = float(np.mean(d))
            axes[0].scatter([idx], [mean_v], color="#facc15", edgecolor="#111827", s=90, zorder=5, label="평균 점수" if idx == 1 else "")
            axes[0].text(idx + 0.16, mean_v, f"평균 {mean_v:.1f}점", va="center", fontweight="bold", fontsize=9.5)

        axes[0].set_title("NCBI ClinVar 실시간 변이 그룹별 치명도 비교", fontsize=12, fontweight="bold", pad=10)
        axes[0].set_ylabel("알고리즘 예측 치명도 점수 (0~100점)")
        axes[0].set_ylim(-5, 108)
        axes[0].legend(loc="upper left", frameon=False)
    else:
        axes[0].text(
            0.5, 0.5,
            "실시간 ClinVar 대조 데이터가 없거나\n오프라인 모드로 실행되었습니다.\n(우측 대표 병원성 변이 검증 결과 참조)",
            ha="center", va="center", fontsize=10.5, color="#4b5563",
        )
        axes[0].set_title("NCBI ClinVar 실시간 변이 그룹별 비교", fontsize=12, fontweight="bold", pad=10)
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    if not bench_df.empty:
        b_sorted = bench_df.iloc[::-1].copy()
        labels = b_sorted["유전자"] + " " + b_sorted["아미노산 변화"] + " (" + b_sorted["변이 (HGVS)"] + ")"
        scores = b_sorted["예측 치명도(점)"].values
        bars = axes[1].barh(labels, scores, color="#b91c1c", edgecolor="white", height=0.55)
        axes[1].axvline(50, color="#6b7280", linestyle="--", linewidth=1, label="고위험 기준선 (50점)")
        axes[1].set_title("ClinVar 등재 대표 병원성(Pathogenic) 변이 예측 점수", fontsize=12, fontweight="bold", pad=10)
        axes[1].set_xlabel("예측 치명도 점수 (0~100점)")
        axes[1].set_xlim(0, 115)
        for bar, sc in zip(bars, scores):
            axes[1].text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2, f"{sc:.1f}점", va="center", fontweight="bold", fontsize=9.5)
        axes[1].legend(loc="lower right", frameon=False)
    else:
        axes[1].text(
            0.5, 0.5,
            "선택된 유전자에 해당하는 대표 벤치마크 변이가 없습니다.",
            ha="center", va="center", fontsize=10.5, color="#4b5563",
        )
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.8)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def load_utr_fasta(utr_path: Path) -> Dict[str, str]:
    """3'UTR FASTA를 읽습니다 (없으면 빈 딕셔너리)."""
    if not utr_path.exists() or not HAS_BIOPYTHON:
        return {}
    return {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(utr_path), "fasta")}


def main() -> None:
    setup_korean_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    self_test()

    user_input = input(
        f"\n분석할 유전자 이름을 입력하세요 (엔터 시 기본 {len(DEFAULT_GENES)}종 {', '.join(DEFAULT_GENES)} 자동 분석): "
    ).strip()

    target_genes = [g.strip().upper() for g in user_input.split(",") if g.strip()] if user_input else DEFAULT_GENES

    if user_input or not FASTA_FILE.exists():
        ok = False
        try:
            ok = fetch_genes_from_ncbi(target_genes, FASTA_FILE, UTR_FILE)
        except Exception as exc:
            print(f"[안내] NCBI 다운로드 실패({exc})")
        if not ok and not FASTA_FILE.exists():
            create_fallback_fasta(FASTA_FILE)

    genes = load_multifasta(FASTA_FILE)
    utrs = load_utr_fasta(UTR_FILE)
    if not genes:
        raise RuntimeError("분석할 유효한 CDS 서열이 없습니다.")

    print(f"\n총 {len(genes)}개 유전자 분석 시작 (Biopython 사용: {HAS_BIOPYTHON})")
    all_df = pd.concat([analyze_gene(name, seq, utrs.get(name, "")) for name, seq in genes.items()],
                       ignore_index=True)
    print(f"총 {len(all_df):,}개 단일 염기 치환 분석 완료")

    live_cv_df, bench_cv_df, cv_status = fetch_clinvar_validation(all_df)
    print(f"[ClinVar 검증] {cv_status}")

    summary_df = plot_1_gene_comparison(all_df, OUT_DIR / "1_gene_ratio_comparison.png")
    plot_2_codon_wobble(all_df, OUT_DIR / "2_codon_position_wobble.png")
    plot_3_vulnerability_heatmap(all_df, OUT_DIR / "3_vulnerability_heatmap.png", clinvar_markers=bench_cv_df)
    top10_codons, aa_rank = plot_4_top10_critical(all_df, OUT_DIR / "4_top10_critical_codons.png")
    plot_5_clinvar_validation(live_cv_df, bench_cv_df, OUT_DIR / "5_clinvar_validation.png")

    stoploss = (all_df[all_df["mutation_type"] == "Stop-loss"]
                .groupby("gene").agg(orig_len=("orig_len", "first"), mut_len=("mut_len", "max"))
                .assign(extra_aa=lambda d: d["mut_len"] - d["orig_len"]))

    summary_df.to_csv(OUT_DIR / "gene_summary.csv", index=False, encoding="utf-8-sig")
    top10_codons.to_csv(OUT_DIR / "top10_critical_codons.csv", index=False, encoding="utf-8-sig")
    aa_rank.to_csv(OUT_DIR / "severity_by_amino_acid.csv", index=False, encoding="utf-8-sig")
    all_df.to_csv(OUT_DIR / "all_mutations.csv", index=False, encoding="utf-8-sig")
    if not bench_cv_df.empty:
        bench_cv_df.drop(columns=["codon_idx", "new_base"], errors="ignore").to_csv(
            OUT_DIR / "clinvar_benchmark.csv", index=False, encoding="utf-8-sig"
        )
    if not live_cv_df.empty:
        live_cv_df.to_csv(OUT_DIR / "clinvar_live_validation.csv", index=False, encoding="utf-8-sig")

    print("\n=== 유전자별 돌연변이 요약 ===")
    print(summary_df.to_string(index=False))
    print("\n=== 종결소실 시 단백질 연장 (3'UTR까지 번역) ===")
    print(stoploss.to_string())
    print("\n=== 가장 치명적인 코돈 Top 10 ===")
    print(top10_codons.to_string(index=False))
    print(f"\n모든 표(CSV)와 한국어 그래프 5종이 '{OUT_DIR.resolve()}' 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
