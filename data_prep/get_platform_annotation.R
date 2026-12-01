# get_platform_annotation.R
#
# GPL10558 (Illumina HumanHT-12 V4) annotation via Bioconductor. Ensembl
# BioMart no longer carries a mapping for this specific array version (only
# older HumanRef-8 v3 / HumanWG-6 v3 remain there), so this is the route for
# it. GPL570 is skipped here since the BioMart script already produced that
# one -- see get_platform_annotation_biomart.py.
#
# ---- personal library (no administrator rights needed) ----
# Packages install into a per-user library under the home directory.
home <- Sys.getenv("HOME", unset = Sys.getenv("USERPROFILE"))
user_lib <- file.path(
    home, "R", paste0("library-", R.version$major, ".",
                      strsplit(R.version$minor, "\\.")[[1]][1])
)
if (!dir.exists(user_lib)) {
    dir.create(user_lib, recursive = TRUE)
    cat("created personal R library at:", user_lib, "\n")
}
.libPaths(c(user_lib, .libPaths()))

# ---- install (only runs the parts not already installed) ----------------
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager", lib = user_lib, repos = "https://cloud.r-project.org")
BiocManager::install("illuminaHumanv4.db", update = FALSE, ask = FALSE, lib = user_lib)

library(illuminaHumanv4.db)
library(AnnotationDbi)

# ---- GPL10558: probe ID -> gene symbol -----------------------------------
gpl10558_map <- AnnotationDbi::select(
    illuminaHumanv4.db,
    keys = keys(illuminaHumanv4.db, keytype = "PROBEID"),
    columns = c("SYMBOL", "GENENAME"),
    keytype = "PROBEID"
)

out_dir <- "data/raw"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
write.table(gpl10558_map, file.path(out_dir, "GPL10558_annotation.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("GPL10558:", nrow(gpl10558_map), "probe-to-gene rows written to",
    file.path(out_dir, "GPL10558_annotation.tsv"), "\n")
