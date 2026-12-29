"""The table shell shared by the summarizers."""


def table(label, title, note, spec, head, lines, place="tbp", sep="6pt", size="small", stretch=""):
    """A full-width table whose caption holds the title and the note. The list of tables shows the title only."""
    return (f"\\begin{{table}}[{place}]\n\\centering\\{size}{stretch}\\setlength{{\\tabcolsep}}{{{sep}}}\n"
            f"\\caption[{title}]{{{title} {note}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}\n\\toprule\n{head}\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
