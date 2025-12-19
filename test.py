import camelot

tables = camelot.read_pdf(
    "data/pdfs/temp.pdf",
    pages="all",
    flavor="lattice"   # try this first
)

print("Number of tables:", tables.n)

tables[0].df
