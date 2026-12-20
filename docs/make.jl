using AuxiliaryFunctions
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

makedocs(
    sitename = "AuxiliaryFunctions.jl",
    modules = [AuxiliaryFunctions],
    checkdocs = :exports,
    plugins = [bib],
    remotes = Dict(".." => (Documenter.Remotes.GitHub("jeremypparker", "AuxiliaryFunctions.jl"),
        get(ENV, "GITHUB_SHA", "master"))),
    format = Documenter.HTML(
        edit_link = "master",
        prettyurls = get(ENV, "CI", "false") == "true",
        assets = String["assets/citations.css"],
    ),
    pages = [
        "Home" => "index.md",
        "Tutorials" => [
            "Time averages" => "tutorials/time-averages.md",
            "Linear symmetry" => "tutorials/symmetry.md",
            "Barriers and reachability" => "tutorials/barriers.md",
            "Lyapunov exponent sums" => "tutorials/lyapunov.md",
            "Periods and parameter search" => "tutorials/periods.md",
            "Checking certificates" => "tutorials/checking.md",
        ],
        "Compiler and passes" => "compiler.md",
        "Research certificates" => "research.md",
        "API reference" => "api.md",
        "References" => "references.md",
    ],
)

if get(ENV, "AUX_DOCS_DEPLOY", "false") == "true"
    deploydocs(repo = "github.com/jeremypparker/AuxiliaryFunctions.jl.git", devbranch = "master")
end
