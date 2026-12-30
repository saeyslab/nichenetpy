import os
import re
from collections.abc import Iterable, Iterator
from typing import overload

from anndata import AnnData

from nichenetpy.network import Network
from nichenetpy.typing import _check_iterable

_pat_gene_alias_info = re.compile(
    r"^((?:(?:\"|').+(?:\"|'))|NA),(?:\"|')?(\d*|NA)(?:\"|')?,((?:(?:\"|').+(?:\"|'))|NA)$"
)
_pat_gene_info = re.compile(
    r"^((?:(?:\"|').+(?:\"|'))|NA),(?:\"|')?(\d+|NA)(?:\"|')?,(?:\"|')?(\d+|NA)(?:\"|')?,((?:(?:\"|').+(?:\"|'))|NA)$"
)


class GeneAliasInfo:
    """
    GeneAliasInfo facilitates gene alias conversion.

    Parameters
    ----------
    arg : str or os.PathLike or dict
        name of the file to read gene alias information from or a dict which contains the alias mappings: alias -> (symbol, entrez).
        The file is a csv file with a header and the columns symbol, entrez and alias, as NicheNet's geneinfo_alias
        files: a missing (unquoted NA) symbol or alias leaves the row out, a missing (NA or empty) entrez id is None,
        blank lines are skipped

    Raises
    ------
    TypeError
        if arg is not of the correct type
    ValueError
        if a line of the file isn't a row of symbol, entrez and alias
        if the file has no rows (only a header, or nothing)
    """

    def __init__(self, arg: str | os.PathLike[str] | dict[str, tuple[str, int | None]]) -> None:
        if isinstance(arg, (str, os.PathLike)):
            with open(arg) as file:
                lines = file.readlines()
            self._mapping = {}
            n_rows = 0
            # the first line is the header; an unquoted NA is a missing value (as R's write.csv writes it), a quoted
            # "NA" is a name; a later row of the same alias replaces an earlier one
            for number, line in enumerate(lines[1:], start=2):
                line = line.rstrip()
                if len(line) == 0:
                    continue
                n_rows += 1
                match = _pat_gene_alias_info.match(line)
                if match is None:
                    raise ValueError(f"line {number} of {arg} isn't a row of symbol, entrez and alias: {line!r}")
                symbol, entrez, alias = match.groups()
                if symbol == "NA" or alias == "NA":
                    continue
                self._mapping[alias.strip("\"'")] = (
                    symbol.strip("\"'"),
                    None if entrez in ("", "NA") else int(entrez),
                )
            if n_rows == 0:
                raise ValueError(f"{arg} has no rows of symbol, entrez and alias")
        elif isinstance(arg, dict):
            # a copy, so add doesn't change the caller's dict
            self._mapping = dict(arg)
        else:
            raise TypeError(f"arg should have type str, os.PathLike or dict, was {type(arg)}")

    def __str__(self) -> str:
        return self._mapping.__str__()

    def __getitem__(self, key: str) -> tuple[str, int | None]:
        """
        The gene symbol and entrez id of the specified alias.

        Parameters
        ----------
        key : str
            the alias

        Returns
        -------
        tuple
            the gene symbol and the entrez id (None if unknown)

        Raises
        ------
        KeyError
            if key isn't a known alias
        """
        try:
            return self._mapping[key]
        except KeyError as error:
            raise KeyError(f"{key} is not a recognized gene") from error

    def __iter__(self) -> Iterator[str]:
        return self._mapping.__iter__()

    def __contains__(self, item: object) -> bool:
        return item in self._mapping

    def add(self, items: Iterable[tuple[str, tuple[str, int | None]]]) -> None:
        """
        Adds new mappings but will not overwrite existing mappings.

        Parameters
        ----------
        items : Iterable
            the new mappings
        """
        for k, v in items:
            if k not in self:
                self._mapping[k] = v

    @overload
    def alias_to_symbol(self, obj: Iterable[str]) -> list[str]: ...

    @overload
    def alias_to_symbol(self, obj: AnnData) -> None: ...

    def alias_to_symbol(self, obj: Iterable[str] | AnnData) -> list[str] | None:
        """
        Converts gene aliases to gene symbols.

        Parameters
        ----------
        obj : Iterable or AnnData
            an object that contains gene symbols

        Returns
        -------
        list of str or None
            a list of gene names post gene alias conversion

        Raises
        ------
        TypeError
            if obj is not of the correct type

        Notes
        -----
        if obj is of type Iterable[str], this function returns a list of gene symbols
        if obj is of type AnnData, this function returns None

        Genes whose gene symbols would be the same keep their original names, so the result only contains a name more
        than once if obj does (for AnnData, the var_names stay unique).
        """
        if type(obj) is list or type(obj) is tuple:
            output = [self[gene][0] if gene in self else gene for gene in obj]
            # genes that would get the same symbol keep their original names. A kept name can be the new symbol of
            # other genes (an alias that is another gene's symbol), which then keep their original names as well, and
            # so on. Per symbol: the positions that have it as a new name (pending) and whether a gene keeps it as its
            # own name (kept); a symbol clashes when it comes from more than one input name. Every position is
            # restored at most once and a symbol's pending positions are restored together, so this is linear in the
            # number of genes, also for long chains of aliases.
            pending: dict[str, list[int]] = {}
            kept: set[str] = set()
            for i, (gene, ngene) in enumerate(zip(obj, output, strict=True)):
                if ngene == gene:
                    kept.add(gene)
                else:
                    pending.setdefault(ngene, []).append(i)
            clashes = [
                ngene for ngene, positions in pending.items() if ngene in kept or len({obj[i] for i in positions}) > 1
            ]
            while len(clashes) > 0:
                for i in pending.pop(clashes.pop(), []):
                    output[i] = obj[i]
                    kept.add(obj[i])
                    # the restored name is now kept, so it clashes with the positions that have it as a new name
                    if obj[i] in pending:
                        clashes.append(obj[i])
            return output
        elif type(obj) is AnnData:
            obj.var_names = self.alias_to_symbol(obj.var_names)
            if "gene" in obj.var:
                obj.var["gene"] = self.alias_to_symbol(obj.var["gene"])
        elif isinstance(obj, Iterable) and not isinstance(obj, str):
            # a list: the genes are indexed to revert duplicate symbols
            return self.alias_to_symbol(list(obj))
        else:
            raise TypeError(f"obj should be an Iterable of gene symbols (not a single str) or AnnData, was {type(obj)}")
        return None


class GeneInfo:
    """
    GeneInfo facilitates gene conversion between mouse and human symbols.

    Parameters
    ----------
    arg : str or os.PathLike or Iterable
        name of the file to read gene alias information from or an Iterable of (human_symbol, mouse_symbol) tuples.
        The file is a csv file with a header and the columns symbol, entrez, entrez_mouse and symbol_mouse, as
        NicheNet's geneinfo files: the symbols are quoted (an unquoted NA is a missing value), blank lines are skipped

    Raises
    ------
    TypeError
        if arg is not of the correct type
    ValueError
        if a line of the file isn't a row of symbol, entrez, entrez_mouse and symbol_mouse
        if the file has no rows (only a header, or nothing)
    """

    def __init__(self, arg: str | os.PathLike[str] | Iterable[tuple[str, str]]) -> None:
        if isinstance(arg, (str, os.PathLike)):
            with open(arg) as file:
                lines = file.readlines()
            pairs = []
            # the first line is the header
            for number, line in enumerate(lines[1:], start=2):
                line = line.rstrip()
                if len(line) == 0:
                    continue
                match = _pat_gene_info.match(line)
                if match is None:
                    raise ValueError(
                        f"line {number} of {arg} isn't a row of symbol, entrez, entrez_mouse and symbol_mouse: {line!r}"
                    )
                symbol, _, _, symbol_mouse = (word.strip("\"'") for word in match.groups())
                pairs.append((symbol, symbol_mouse))
            if len(pairs) == 0:
                raise ValueError(f"{arg} has no rows of symbol, entrez, entrez_mouse and symbol_mouse")
            self.__init__(pairs)  # type: ignore[misc]
        elif isinstance(arg, Iterable):
            # a list, so a generator is not exhausted after the first mapping; missing symbols ("NA") are left out in
            # both directions
            pairs = [(sh, sm) for sh, sm in arg if sh != "NA" and sm != "NA"]
            # one to many
            self._human2mouse = Network(pairs)
            # one to one
            self._mouse2human = {sm: sh for sh, sm in pairs}
        else:
            raise TypeError(f"arg should have type str, os.PathLike or Iterable[tuple[str, str]], was {type(arg)}")

    def __getitem__(self, key: str) -> set[str] | str:
        if key in self._human2mouse._index:
            return self._human2mouse[key]
        elif key in self._mouse2human:
            return self._mouse2human[key]
        else:
            raise KeyError(f"{key} is not a recognized gene")

    def __contains__(self, item: object) -> bool:
        return item in self._human2mouse._index or item in self._mouse2human.keys()

    def convert_human_to_mouse_symbols(self, symbols: Iterable[str]) -> Iterable[str | None]:
        """
        Converts human gene symbols to their mouse one-to-one orthologs

        Parameters
        ----------
        symbols : Iterable of str
            the human gene symbols to convert

        Returns
        -------
        Iterable of str
            the mouse gene symbols or None for genes that aren't recognized (computed while iterating)

        Raises
        ------
        TypeError
            if symbols is a str or isn't an Iterable
        """
        _check_iterable(symbols, "symbols", "gene symbols")
        # this does the same as the NicheNetR equivalent but it makes no sense to me (Victor)
        return (
            next(self._human2mouse.mapping_iter(symbol)) if symbol in self._human2mouse._index else None
            for symbol in symbols
        )

    def convert_mouse_to_human_symbols(self, symbols: Iterable[str]) -> Iterable[str | None]:
        """
        Converts mouse gene symbols to their human one-to-one orthologs

        Parameters
        ----------
        symbols : Iterable of str
            the mouse gene symbols to convert

        Returns
        -------
        Iterable of str
            the human gene symbols or None for genes that aren't recognized (computed while iterating)

        Raises
        ------
        TypeError
            if symbols is a str or isn't an Iterable
        """
        _check_iterable(symbols, "symbols", "gene symbols")
        return (self._mouse2human.get(symbol) for symbol in symbols)
