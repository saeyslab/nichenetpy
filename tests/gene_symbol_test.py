# type: ignore

"""
Here we test if the gene symbol conversion is the same as in NicheNetR.
"""

import os
from collections import OrderedDict

import pytest
from common import get_network_files, network_path

from nichenetpy.gene_symbol import GeneAliasInfo, GeneInfo

get_network_files()
mouse_alias_info = GeneAliasInfo(os.path.join(network_path, "geneinfo_alias_mouse.csv"))
human_alias_info = GeneAliasInfo(os.path.join(network_path, "geneinfo_alias_human.csv"))
gene_info = GeneInfo(os.path.join(network_path, "geneinfo.csv"))


def template_gene_alias_info(alias_info, alias, exp):
    res = alias_info[alias]
    assert res == exp, f"expected symbol {exp} for alias {alias}, got {res}"


def test_convert_alias_to_gene_mouse_0():
    template_gene_alias_info(mouse_alias_info, "0610005C13Rik", ("0610005C13Rik", 71661))


def test_convert_alias_to_gene_mouse_1():
    template_gene_alias_info(mouse_alias_info, "AI182092", ("0610005C13Rik", 71661))


def test_convert_alias_to_gene_mouse_2():
    template_gene_alias_info(mouse_alias_info, "Smap", ("1110004F10Rik", 56372))


def test_convert_alias_to_gene_mouse_3():
    template_gene_alias_info(mouse_alias_info, "c11orf1", ("1110032A03Rik", 68721))


def test_convert_alias_to_gene_mouse_4():
    template_gene_alias_info(mouse_alias_info, "13.MMHAP42FLE1", ("13.MMHAP42FLE1", 110442))


def test_convert_alias_to_gene_mouse_5():
    template_gene_alias_info(mouse_alias_info, "B-1,4-GalT", ("B4galt1", 14595))


def test_convert_alias_to_gene_human_0():
    template_gene_alias_info(human_alias_info, "A1BG", ("A1BG", 1))


def test_convert_alias_to_gene_human_1():
    template_gene_alias_info(human_alias_info, "A1B1", ("A1BG", 1))


def test_convert_alias_to_gene_human_2():
    template_gene_alias_info(human_alias_info, "A2M-AS1", ("A2M-AS1", 144571))


def test_convert_alias_to_gene_human_3():
    template_gene_alias_info(human_alias_info, "DJS", ("ABCC2", 1244))


def test_convert_alias_to_gene_human_4():
    template_gene_alias_info(human_alias_info, "PALMCOX", ("ACOX1", 51))


def alias_to_symbol_template(input, exp, sort=False):
    res = mouse_alias_info.alias_to_symbol(input)
    if sort:
        res.sort()
    assert res == exp, f"expected mouse_alias_info({input}) == {exp}, got {res}"


def test_alias_to_symbol_no_doubles_list():
    alias_to_symbol_template(
        ["AI182092", "Bap18", "102g4T7", "10T"], ["0610005C13Rik", "0610010K14Rik", "102g4T7", "10T"]
    )


def test_alias_to_symbol_doubles_list():
    alias_to_symbol_template(
        ["1010001B22Rik", "109F12R2", "AW987535", "C79326"], ["1010001B22Rik", "109F12R", "AW987535", "1110008P14Rik"]
    )


def test_alias_to_symbol_no_list():
    alias_to_symbol_template(
        {"c11orf1", "AW556386", "Gm24413", "AU041756"},
        ["1110032A03Rik", "1500011B03Rik", "1600017P15Rik", "1700003E16Rik"],
        sort=True,
    )


def test_alias_to_symbol_chained_aliases_unique():
    # B and D both map to C, so they keep their names; B is then also A's new symbol, so A keeps its name as well
    info = GeneAliasInfo({"A": ("B", 1), "B": ("C", 2), "D": ("C", 2)})
    assert info.alias_to_symbol(["A", "B", "D"]) == ["A", "B", "D"]
    # a longer chain needs a round per link; genes that don't clash are still converted
    info = GeneAliasInfo({"A": ("B", 1), "B": ("C", 2), "C": ("D", 3), "E": ("D", 3), "F": ("G", 4)})
    assert info.alias_to_symbol(["A", "B", "C", "E", "F"]) == ["A", "B", "C", "E", "G"]
    # a name that occurs twice in the input stays twice
    assert info.alias_to_symbol(["F", "F", "X"]) == ["G", "G", "X"]
    # aliases that are each other's symbol are swapped, as there is no clash
    assert GeneAliasInfo({"A": ("B", 1), "B": ("A", 2)}).alias_to_symbol(["A", "B"]) == ["B", "A"]


def test_alias_to_symbol_long_chain():
    # a_i -> a_(i+1) and a_k -> c, z -> c: the clash at c makes every gene of the chain keep its name
    k = 5000
    mapping = {f"a{i}": (f"a{i + 1}", i) for i in range(1, k)} | {f"a{k}": ("c", k), "z": ("c", k + 1)}
    genes = [f"a{i}" for i in range(1, k + 1)] + ["z"]
    assert GeneAliasInfo(mapping).alias_to_symbol(genes) == genes


def test_alias_to_symbol_not_iterable():
    with pytest.raises(TypeError):
        mouse_alias_info.alias_to_symbol(72)


def convert_human_to_mouse_template(input, exp, sort=False):
    res = list(gene_info.convert_human_to_mouse_symbols(input))
    if sort:
        res.sort()
    assert res == exp, f"expected gene_info.convert_human_to_mouse_symbols({input}) == {exp}, got {res}"


def convert_mouse_to_human_template(input, exp, sort=False):
    res = list(gene_info.convert_mouse_to_human_symbols(input))
    if sort:
        res.sort()
    assert res == exp, f"expected gene_info.convert_mouse_to_human_symbols({input}) == {exp}, got {res}"


def test_convert_human_to_mouse_0():
    convert_human_to_mouse_template(
        ["MSC", "A2M", "CTAGE4", "CYCTP", "TRD", "ENO3", "BRCC3"], ["Msc", "A2m", None, None, None, "Eno3", "Brcc3"]
    )


def test_convert_human_to_mouse_1():
    convert_human_to_mouse_template(["FABP9", "SPATA22", "CES3", "CYP4F8"], ["Fabp9", "Spata22", "Ces3b", "Cyp4f37"])


def test_convert_human_to_mouse_2():
    convert_human_to_mouse_template(["PRAMEF14", "PRAMEF15", "PRAMEF17", "PRAMEF20"], [None, None, None, None])


def test_convert_mouse_to_human_0():
    convert_mouse_to_human_template(
        ["Boll", "Ts(1<13>)70H", "Igkv11-125", "A2m", "Rps27rt", "Gm45261", "A1cf"],
        ["BOLL", None, None, "A2M", "RPS27", None, "A1CF"],
    )


def test_convert_mouse_to_human_1():
    convert_mouse_to_human_template(["Adh1", "Clec2m", "Alg10b", "Fbxw10"], [None, None, "ALG10B", "FBXW10"])


def test_convert_mouse_to_human_2():
    convert_mouse_to_human_template(["Ssxb3", "Ssx9", "Ssxb10", "Ssxb9"], [None, None, None, None])


def test_gene_alias_info_dict_subclass():
    mapping = {"A1": ("SYM", 1), "B1": ("OTHER", None)}
    assert GeneAliasInfo(OrderedDict(mapping)).alias_to_symbol(["A1", "X"]) == GeneAliasInfo(mapping).alias_to_symbol(
        ["A1", "X"]
    )


def test_gene_alias_info_add_keeps_caller_dict():
    mapping = {"A1": ("SYM", 1)}
    alias_info = GeneAliasInfo(mapping)
    alias_info.add([("B1", ("OTHER", None))])
    assert mapping == {"A1": ("SYM", 1)}
    assert alias_info["B1"] == ("OTHER", None)


def test_gene_alias_info_file_missing_values(tmp_path):
    # an unquoted NA is a missing value (R's write.csv): a row without symbol or alias is left out, a missing entrez id
    # is None; a quoted "NA" is a name; blank lines are skipped
    filename = tmp_path / "alias.csv"
    filename.write_text(
        '"symbol","entrez","alias"\n'
        '"S0",7,"A0"\n'
        '"S1",NA,"A1"\n'
        '"S2",,"A2"\n'
        'NA,5,"A3"\n'
        '"S4",6,NA\n'
        '"NA",8,"A5"\n'
        '"S6",9,"NA"\n'
        "\n"
    )
    alias_info = GeneAliasInfo(filename)
    assert dict(alias_info._mapping) == {
        "A0": ("S0", 7),
        "A1": ("S1", None),
        "A2": ("S2", None),
        "A5": ("NA", 8),
        "NA": ("S6", 9),
    }


def test_gene_alias_info_file_invalid_line(tmp_path):
    filename = tmp_path / "alias.csv"
    filename.write_text('"symbol","entrez","alias"\n"S0",7,"A0"\n"S1",x,"A1"\n')
    with pytest.raises(ValueError, match="line 3 of .* isn't a row of symbol, entrez and alias"):
        GeneAliasInfo(filename)


def test_gene_alias_info_human_missing_alias():
    # NicheNet's human table has a row "XK",7504,NA: the missing alias isn't the name "NA" (as in NicheNetR)
    assert "NA" not in human_alias_info
    assert human_alias_info.alias_to_symbol(["NA", "CD4"]) == ["NA", "CD4"]


_GENE_INFO_HEADER = '"symbol","entrez","entrez_mouse","symbol_mouse"\n'


def test_gene_info_file_blank_lines(tmp_path):
    # blank lines are skipped, anywhere in the file
    filename = tmp_path / "geneinfo.csv"
    filename.write_text(_GENE_INFO_HEADER + '\n"TNF",7124,21926,"Tnf"\n\n"IL6",3569,16193,"Il6"\n\n')
    gene_info = GeneInfo(filename)
    assert gene_info["TNF"] == {"Tnf"}
    assert gene_info["IL6"] == {"Il6"}


def test_gene_info_file_invalid_line(tmp_path):
    # the symbols are quoted (an unquoted NA is a missing value), a line with unquoted symbols isn't a row
    filename = tmp_path / "geneinfo.csv"
    filename.write_text(_GENE_INFO_HEADER + '"TNF",7124,21926,"Tnf"\nIL6,3569,16193,Il6\n')
    with pytest.raises(ValueError, match="line 3 of .* isn't a row of symbol, entrez, entrez_mouse and symbol_mouse"):
        GeneInfo(filename)


@pytest.mark.parametrize("body", ["", "\n\n"], ids=["header-only", "blank-lines"])
def test_gene_info_file_without_rows(tmp_path, body):
    filename = tmp_path / "geneinfo.csv"
    filename.write_text(_GENE_INFO_HEADER + body)
    with pytest.raises(ValueError, match="has no rows of symbol, entrez, entrez_mouse and symbol_mouse"):
        GeneInfo(filename)


@pytest.mark.parametrize("body", ["", "\n\n"], ids=["header-only", "blank-lines"])
def test_gene_alias_info_file_without_rows(tmp_path, body):
    filename = tmp_path / "alias.csv"
    filename.write_text('"symbol","entrez","alias"\n' + body)
    with pytest.raises(ValueError, match="has no rows of symbol, entrez and alias"):
        GeneAliasInfo(filename)
