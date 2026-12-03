r"""Step 0: download every public raw file the project uses into data\raw\<source>\ and check it against our copy.

Written 2 Dec 2026. These files were first downloaded by hand (26-29 Nov 2026); this script records exactly where
each came from, and the size + MD5 checksum of the copy we used, so anyone can get the same files and prove they match.

  * Never overwrites: a file that is already there is only checked, not downloaded again.
  * After each file it prints SAME (identical to the copy used in the paper) or DIFFERENT.
  * FlyBase, GenAge, SynergyAge and the paper files are frozen releases, so they should come back SAME.
    NCBI (updated daily), the Alliance file and the STRING v12 files can be replaced upstream; DIFFERENT there means
    the source has changed since Nov 2026, not that something broke.

Files made by other scripts (not here):
  UniProt fly proteome TSV          -> 02_features\10_make_protein_ai_features.py
  UniProt entries (EBI Proteins API) -> 01_data\11_download_uniprot_pages.py
  AlphaFold fly archive              -> 01_data\14_download_alphafold.py
  GenAge per-gene pages             -> 01_data\01_scrape_genage_fly.py
Files downloaded by hand from the publishers (not open access to scripts), kept in data\raw\Amir_downloads\:
  Parker 2020 G3 supplement (RNAi manuscript supplementary data_G3.xlsx), Durham 2014 Nat Commun + supplements,
  Murali 2024 PhD thesis (eprints.lancs.ac.uk/id/eprint/227064), Paik 2012, Copeland 2009, Ren 2009, and others.

Run:  %run "F:/Fly Longevity Gene Prediction/publication/python_code/01_data/00_download_raw_data.py"
      add  check  to only check the files you already have, without downloading anything.
Optional argument: project folder (default F:\Fly Longevity Gene Prediction).
"""
import hashlib, sys, time, urllib.request
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "check"]
CHECK_ONLY = "check" in sys.argv[1:]
ROOT = Path(args[0]) if args else Path(r"F:\Fly Longevity Gene Prediction")
RAW = ROOT / "data" / "raw"

FB = "https://s3ftp.flybase.org/releases/FB2026_03/precomputed_files"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"

# (folder in data\raw, file name, URL, size in bytes of our copy, MD5 of our copy)
FILES = [
    # FlyBase release FB2026_03 (files generated 31 Aug 2026), CC BY 4.0. Downloaded 26-28 Nov 2026.
    ("flybase", "FlyCellAtlas_slimmed_gene_expression_fb_2026_03.tsv.gz", f"{FB}/genes/", 914242, "d8e928d3e62e41b299c168c5c58a60e5"),
    ("flybase", "dmel_classical_and_insertion_allele_descriptions_fb_2026_03.tsv.gz", f"{FB}/alleles/", 3521133, "b5ad75f69c4694c7abb7560d26cfeba9"),
    ("flybase", "dmel_human_orthologs_disease_fb_2026_03.tsv.gz", f"{FB}/orthologs/", 765078, "70195c17aee76e645ae5ff1a75d90b51"),
    ("flybase", "dmel_paralogs_fb_2026_03.tsv.gz", f"{FB}/orthologs/", 3507569, "ff269178c6da757729d0609d54bc6000"),
    ("flybase", "entity_publication_fb_2026_03.tsv.gz", f"{FB}/references/", 33740444, "3be085f949b9ee43526cf59750f0117d"),
    ("flybase", "fb_synonym_fb_2026_03.tsv.gz", f"{FB}/synonyms/", 11943023, "a7814e7469ae6bd417c92184cc3a4782"),
    ("flybase", "fbgn_NAseq_Uniprot_fb_2026_03.tsv.gz", f"{FB}/genes/", 5173897, "1c653c2914e2a1b8b8f6d0f86444f17d"),
    ("flybase", "fbgn_annotation_ID_fb_2026_03.tsv.gz", f"{FB}/genes/", 239903, "561ce54bf4a7d67426b8a547a64ed39c"),
    ("flybase", "fbrf_pmid_pmcid_doi_fb_2026_03.tsv.gz", f"{FB}/references/", 3710683, "3427b2dc8bfa1cb5244ce85db0a04089"),
    ("flybase", "gene_association.fb.gz", f"{FB}/go/", 2425486, "266d8ea3d978318a7912472d37a13c0b"),
    ("flybase", "gene_genetic_interactions_fb_2026_03.tsv.gz", f"{FB}/genes/", 330824, "22620ed7c9a71397bd1dc8fdfec35e0b"),
    ("flybase", "gene_group_data_fb_2026_03.tsv.gz", f"{FB}/genes/", 148791, "8cc09c45da3d1eb9e0e258ddab0fb6bc"),
    ("flybase", "gene_rpkm_matrix_fb_2026_03.tsv.gz", f"{FB}/genes/", 2198157, "e48ad0623b60de9e4e65d3b3e80d2bf2"),
    ("flybase", "gene_rpkm_report_fb_2026_03.tsv.gz", f"{FB}/genes/", 11369229, "ee7434f4b9461f462d84ce8903bc370e"),
    ("flybase", "genotype_phenotype_data_fb_2026_03.tsv.gz", f"{FB}/alleles/", 4295132, "d95f46bbf2f6390b695ccc3c4c1403c7"),
    ("flybase", "go-basic.obo.gz", f"{FB}/ontologies/", 4511384, "b36b5f1564cb5b3395ab27e3a0e1f943"),
    ("flybase", "high-throughput_gene_expression_fb_2026_03.tsv.gz", f"{FB}/genes/", 25841525, "bc3b87ae067a88432d5f8e7d1463a299"),
    ("flybase", "physical_interactions_mitab_fb_2026_03.tsv.gz", f"{FB}/genes/", 3374993, "cf96f91092b955881f04cc0f2616c719"),
    ("flybase", "stocks_FB2026_03.tsv.gz", f"{FB}/stocks/", None, "cc8a6fec263e1c7e2f9bc2719332eb56"),
    ("flybase", "transgenic_construct_descriptions_fb_2026_03.tsv.gz", f"{FB}/transposons/", None, "9e7e32cef04e33b7f4b96e86bd371240"),
    # GenAge model organisms, Build 21 (28 Aug 2023), CC BY 3.0. Downloaded 26 Nov 2026. genage_models.csv is inside the zip.
    ("genage", "models_genes.zip", "https://genomics.senescence.info/genes/", 48796, "a4d32643f938ed467d83601d8ed41863"),
    # SynergyAge (data April 2020). Downloaded 26 Nov 2026.
    ("synergyage", "models.json", "https://synergyage.info/static/curation/download/", 4484121, "9823ed6cb619a9f8b70dc66fccbe3d63"),
    ("synergyage", "model_interactions.json", "https://synergyage.info/static/curation/download/", 1091198, "78aca70af2ece90399e2ff04da0baf67"),
    ("synergyage", "database.csv", "https://synergyage.info/static/curation/download/", 1609544, "c0d08a0f10c1a748a51c42d1c01791ee"),
    # STRING v12.0, fly (taxon 7227), CC BY 4.0. Downloaded 27 Nov 2026.
    ("string", "7227.protein.links.detailed.v12.0.txt.gz", "https://stringdb-downloads.org/download/protein.links.detailed.v12.0/", 44521371, "1212fabff5e11416f11e4d43fdb556c4"),
    ("string", "7227.protein.links.v12.0.txt.gz", "https://stringdb-downloads.org/download/protein.links.v12.0/", 27962293, "6126649ece2ddf53695ae3035ee76a94"),
    ("string", "7227.protein.aliases.v12.0.txt.gz", "https://stringdb-downloads.org/download/protein.aliases.v12.0/", 4617999, "e63266fdaf7ce04727d5001796928a49"),
    # Alliance of Genome Resources, combined orthology, CC BY 4.0. Downloaded 27 Nov 2026.
    ("alliance", "ORTHOLOGY-ALLIANCE_COMBINED.tsv.gz", "https://fms.alliancegenome.org/download/", 15302140, "c684c49f4d6a25f2bb8b9f325b383db1"),
    # NCBI Gene, public domain. Downloaded 27 Nov 2026 (these files are rebuilt daily).
    ("ncbi", "gene_orthologs.gz", "https://ftp.ncbi.nlm.nih.gov/gene/DATA/", 131356206, "fbf2ce760cf8d9991ca3eb962a824954"),
    ("ncbi", "Homo_sapiens.gene_info.gz", "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/", 5177385, "f6edbf37c85f9b2fffe4e6a7b188de8f"),
    ("ncbi", "Mus_musculus.gene_info.gz", "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/", 3937726, "10721cb678950dd587a07e66d5753671"),
    # Lifespan screen papers (open access), from Europe PMC. Downloaded 27 Nov 2026.
    # supp.zip holds the supplements; the .doc / .xls used by script 03 were unpacked from it.
    # Europe PMC builds the zip fresh on every download (new time stamps), so for supp.zip the checksum
    # is taken over the files INSIDE the zip (names + their MD5s), not over the zip itself.
    ("screens/PMC151307", "fulltext.xml", f"{EPMC}/PMC151307/fullTextXML#", None, "acd98a0d402cc13c5e3be9c0126dd1bf"),
    ("screens/PMC151307", "supp.zip", f"{EPMC}/PMC151307/supplementaryFiles#", None, "c52f73cdb0bae46cf424caed56539507"),
    ("screens/PMC4021436", "fulltext.xml", f"{EPMC}/PMC4021436/fullTextXML#", None, "fe6577bda4d34ceb83394fc6c7468061"),
    ("screens/PMC4021436", "supp.zip", f"{EPMC}/PMC4021436/supplementaryFiles#", None, "ade7b3764dd7bec6e63b0be4a52df76e"),
    ("screens/PMC13436962", "fulltext.xml", f"{EPMC}/PMC13436962/fullTextXML#", None, "ec742f809a771843468b8fb011fcb946"),
    ("screens/PMC13436962", "supp.zip", f"{EPMC}/PMC13436962/supplementaryFiles#", None, "357758c99ed09e41329553ca15e75c48"),
    ("screens/PMC2664319", "fulltext.xml", f"{EPMC}/PMC2664319/fullTextXML#", None, "f63ebb489ebe550b32b13b6dd19049c7"),
    ("screens/PMC2806004", "fulltext.xml", f"{EPMC}/PMC2806004/fullTextXML#", None, "bea8e37ea5bdf03e4fd25c57d1575ec6"),
    ("screens/PMC2806004", "supp.zip", f"{EPMC}/PMC2806004/supplementaryFiles#", None, "2b206106afb08e735fdcb558d166d93b"),
    ("screens/PMC3359393", "fulltext.xml", f"{EPMC}/PMC3359393/fullTextXML#", None, "c0a702a29ad2563a9e7409f9a77b3ae2"),
    ("screens/PMC4631106", "fulltext.xml", f"{EPMC}/PMC4631106/fullTextXML#", None, "b61df06baed4240a82085ef118ca9748"),
    ("screens/PMC4631106", "supp.zip", f"{EPMC}/PMC4631106/supplementaryFiles#", None, "7cac82c94f0b3a5fb2023051ece7e4c1"),
    ("screens/PMC7056975", "fulltext.xml", f"{EPMC}/PMC7056975/fullTextXML#", None, "8d1452d7346f185b326fed8ca4303d52"),
    ("screens/PMC7056975", "supp.zip", f"{EPMC}/PMC7056975/supplementaryFiles#", None, "68a0c248fad31b1ef63d51a2981f2e5e"),
    ("screens/PMC7077879", "fulltext.xml", f"{EPMC}/PMC7077879/fullTextXML#", None, "c331645febbba0e363ebd7f60d8bc603"),
    ("screens/PMC7077879", "supp.zip", f"{EPMC}/PMC7077879/supplementaryFiles#", None, "e37de67642d9035206441a92af88f31e"),
    ("screens/PMC9010116", "fulltext.xml", f"{EPMC}/PMC9010116/fullTextXML#", None, "71063639b8eb36748e000dc8e5e96550"),
    ("screens/PMC9010116", "supp.zip", f"{EPMC}/PMC9010116/supplementaryFiles#", None, "de05237596c698dc8e11f9edfc0ec58f"),
    ("screens/PMC9683069", "fulltext.xml", f"{EPMC}/PMC9683069/fullTextXML#", None, "8ca7189e0d4d4f8078df2f53ef049f60"),
    ("screens/PMC9683069", "supp.zip", f"{EPMC}/PMC9683069/supplementaryFiles#", None, "e1fc6e6cc8a514bb45a2cede32a66bd9"),
    # Single supplement files from PLoS (Magwire 2010 S5 = script 06; Tsou 2012 S3 = script 04c)
    ("screens/PMC2912381", "pgen.1001037.s005.xls", "https://journals.plos.org/plosgenetics/article/file?type=supplementary&id=10.1371/journal.pgen.1001037.s005#", 436224, "5a126fa7714e1168e46da0b802cc4535"),
    ("screens/PMC3427330", "pone.0043112.s003.tiff", "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0043112.s003#", 3489343, "2ca1722db12e160753f762ce1d8339d8"),
]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def zip_contents_md5(path):
    import zipfile
    z, h = zipfile.ZipFile(path), hashlib.md5()
    for n in sorted(z.namelist()):
        h.update(n.encode())
        h.update(hashlib.md5(z.read(n)).hexdigest().encode())
    return h.hexdigest()


def url_of(base, name):
    # a base ending in "#" is the full URL already (Europe PMC / PLoS); otherwise add the file name
    return base[:-1] if base.endswith("#") else base + name


def download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fly-longevity-download/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    tmp.rename(dest)


same = different = missing = 0
for folder, name, base, size, checksum in FILES:
    dest = RAW / folder / name
    if not dest.exists():
        if CHECK_ONLY:
            print(f"MISSING    {folder}/{name}")
            missing += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {folder}/{name} ...", flush=True)
        try:
            download(url_of(base, name), dest)
        except Exception as e:
            print(f"FAILED     {folder}/{name}: {e}   (URL: {url_of(base, name)})")
            missing += 1
            continue
        time.sleep(1)
    if name == "supp.zip":
        ok = zip_contents_md5(dest) == checksum
    else:
        ok = md5(dest) == checksum and (size is None or dest.stat().st_size == size)
    same += ok
    different += not ok
    print(f"{'SAME     ' if ok else 'DIFFERENT'}  {folder}/{name}")

# GenAge: the table used everywhere is the csv inside the zip
zip_path, csv_path = RAW / "genage" / "models_genes.zip", RAW / "genage" / "genage_models.csv"
if zip_path.exists() and not csv_path.exists() and not CHECK_ONLY:
    import zipfile
    zipfile.ZipFile(zip_path).extract("genage_models.csv", csv_path.parent)
if csv_path.exists():
    print(f"{'SAME     ' if md5(csv_path) == '7d31048795219f221b351d61acedb21a' else 'DIFFERENT'}  genage/genage_models.csv")

print(f"\n{same} same as the paper's copy, {different} different, {missing} missing or failed.")
