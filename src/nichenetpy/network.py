import os
from collections.abc import Collection, Iterator
from typing import Generic, Self, overload

import numpy as np
import pandas as pd

from nichenetpy.io import read_network, read_weighted_network
from nichenetpy.typing import GeneSymbol, _is_float


def _links_from_mapping(mapping: object, columns: list[str]) -> list[tuple]:
    # the links of a mapping (a list of tuples or a DataFrame with the columns), checked: tuples with one element per
    # column, the third element (weight) a float
    if type(mapping) is pd.DataFrame:
        missing = [column for column in columns if column not in mapping.columns]
        if len(missing) > 0:
            raise ValueError(
                f"mapping should have the columns {', '.join(map(repr, columns))}, "
                f"is missing {', '.join(map(repr, missing))}"
            )
        links = list(zip(*(mapping[column].tolist() for column in columns), strict=True))
        # the links are tuples of the right length; with a numpy int or float weight column (kinds i, u and f), the
        # weights are ints or floats, so the links don't need to be checked one by one; other columns, also the
        # nullable pandas dtypes (which can hold pd.NA) and complex numbers, are checked as a list
        weight_dtype = mapping["weight"].dtype if len(columns) == 3 else None
        if len(columns) == 2 or (isinstance(weight_dtype, np.dtype) and weight_dtype.kind in "iuf"):
            return links
    elif type(mapping) is list:
        links = mapping
    else:
        raise TypeError(f"mapping should have type list or pandas.DataFrame, was {type(mapping)}")
    for link in links:
        if not isinstance(link, tuple):
            raise TypeError(f"the links in mapping should have type tuple, was {type(link)}")
        if len(link) != len(columns):
            raise ValueError(f"the links in mapping should be tuples ({', '.join(columns)}), was {link!r}")
        # type(...) is float first: _is_float (an isinstance check against numbers.Real) is slower
        if len(columns) == 3 and type(link[2]) is not float and not _is_float(link[2]):
            raise TypeError(f"the weights in mapping should have type float, was {type(link[2])} in {link!r}")
    return links


class Network(Generic[GeneSymbol]):
    """
    A network with links. This is in essence a one to many mapping.

    Parameters
    ----------
    mapping : list or pandas.DataFrame or None
        list of tuples (from, to) or pandas dataframe with keys ("from", "to")
    filename : str or os.PathLike or None
        name of the file to read the network from

    Raises
    ------
    TypeError
        if the arguments have the wrong type, or a link in mapping isn't a tuple
    ValueError
        if neither mapping nor filename is provided, a link in mapping doesn't have 2 elements, or the dataframe
        doesn't have the "from" and "to" columns

    Attributes
    ----------
    _mapping : list
        list of tuples (from, to), sorted by "from"
    _index : dict
        index for the mapping

    Notes
    -----
    The network stores a copy of the links sorted by "from" (the order of the links with the same "from" is kept), so
    the list that is passed doesn't need to be sorted and can be changed afterwards.
    """

    @overload
    def __init__(self, mapping: list[tuple[GeneSymbol, GeneSymbol]] | pd.DataFrame, filename: None = None) -> None: ...

    @overload
    def __init__(self, mapping: None = None, *, filename: str | os.PathLike[str]) -> None: ...

    def __init__(
        self,
        mapping: list[tuple[GeneSymbol, GeneSymbol]] | pd.DataFrame | None = None,
        filename: str | os.PathLike[str] | None = None,
    ) -> None:
        self._mapping: list[tuple[GeneSymbol, GeneSymbol]]
        # the (from, to) pairs for __contains__, None until it's needed (built by __contains__, reset by _build_index)
        self._pairs: set[tuple[GeneSymbol, GeneSymbol]] | None
        if mapping is not None:
            mapping = _links_from_mapping(mapping, ["from", "to"])
            # a sorted copy: the index needs the links of a "from" value next to each other, and the caller's list
            # mustn't be shared (sorting is stable and fast for a list that's already sorted)
            self._mapping = sorted(mapping, key=lambda x: x[0])
        elif filename is not None:
            if not isinstance(filename, (str, os.PathLike)):
                raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
            self._mapping = sorted(read_network(filename), key=lambda x: x[0])  # type: ignore[arg-type] # if filename is None then self._mapping has type list[tuple[str, str]]
        else:
            raise ValueError("either mapping or filename must be provided as arguments")
        self._index: dict[GeneSymbol, list[int]] = {}
        self._build_index()

    def __str__(self) -> str:
        return self._mapping.__str__()

    def __getitem__(self, key: GeneSymbol) -> set[GeneSymbol]:
        """
        The "to" values that correspond with the specified "from" value.

        Parameters
        ----------
        key : gene_t
            the "from" value

        Returns
        -------
        set
            the "to" values in the mapping

        Raises
        ------
        KeyError
            if there is no link with key as "from" value
        """
        return set(self.mapping_iter(key))

    def __len__(self) -> int:
        return len(self._mapping)

    def __iter__(self) -> Iterator[tuple[GeneSymbol, GeneSymbol]]:
        return self._mapping.__iter__()

    def __contains__(self, item: tuple) -> bool:
        if self._pairs is None:
            self._pairs = {link[:2] for link in self._mapping}
        return tuple(item[:2]) in self._pairs

    def _build_index(self) -> None:
        self._index.clear()
        self._pairs = None  # the pairs set is invalidated, next call to __contains__ will rebuild it
        for i, item in enumerate(self._mapping):
            if item[0] in self._index:
                self._index[item[0]][1] += 1
            else:
                self._index[item[0]] = [i, 1]

    def key_iter(self) -> Iterator[GeneSymbol]:
        """
        Iterates over the "from" values in the mapping.

        Yields
        ------
        gene_t
            the "from" values in the mapping
        """
        return (self._mapping[start][0] for start, _ in self._index.values())

    def item_iter(self) -> Iterator[tuple[GeneSymbol, set[GeneSymbol]]]:
        """
        Iterates over the "from" values in the mapping along with the corresponding "to" values.

        Yields
        ------
        tuple
            the "from" values in the mapping and a list of corresponding "to" values
        """
        return ((key, self[key]) for key in self.key_iter())

    def mapping_iter(self, key: GeneSymbol) -> Iterator[GeneSymbol]:
        """
        Iterates over the "to" values that correspond with the specified "from" value.

        Parameters
        ----------
        key : gene_t
            the "from" value

        Yields
        ------
        tuple
            the "to" values in the mapping

        Raises
        ------
        KeyError
            if there is no link with key as "from" value (when the iteration starts)
        """
        try:
            start, count = self._index[key]
        except KeyError as error:
            raise KeyError(f"there is no edge with '{key}' as source") from error
        for item in self._mapping[start : start + count]:
            yield item[1]

    def get_all(self) -> set[GeneSymbol]:
        """
        Return all values that are present in the network.

        Returns
        -------
        set
            all values present in the network (the "from" and "to" values, not the weights of a WeightedNetwork)
        """
        return {gene for link in self._mapping for gene in link[:2]}

    def subset(self, from_to: Collection[tuple[GeneSymbol, GeneSymbol]]) -> Self:
        """
        Subset the network by the provided links.

        Parameters
        ----------
        from_to : Collection
            collection of tuples (from, to) to subset by

        Returns
        -------
        Network
            the subsetted network

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        """
        if not isinstance(from_to, Collection):
            raise TypeError(f"from_to should be a Collection of tuple[GeneSymbol, GeneSymbol], was {type(from_to)}")
        return type(self)(mapping=[tup for tup in self._mapping if (tup[0], tup[1]) in from_to])

    def subset_sep(self, fr: Collection[GeneSymbol] | None = None, to: Collection[GeneSymbol] | None = None) -> Self:
        """
        Subset the network by the provided "from" and "to" values.

        Parameters
        ----------
        fr : Collection or None
            collection of "from" values to subset by
        to : Collection or None
            collection of "to" values to subset by

        Returns
        -------
        Network
            the subsetted network

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        """
        if fr is not None and not isinstance(fr, Collection):
            raise TypeError(f"fr should be a Collection of gene_t, was {type(fr)}")
        if to is not None and not isinstance(to, Collection):
            raise TypeError(f"to should be a Collection of gene_t, was {type(to)}")
        return type(self)(
            mapping=[tup for tup in self._mapping if (fr is None or tup[0] in fr) and (to is None or tup[1] in to)]
        )

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the network to a dataframe

        Returns
        -------
        pandas.DataFrame
            the network as a dataframe (one row per link, duplicate links appear once)
        """
        # built directly from the links (works for an empty network, keeps the order of the links)
        return pd.DataFrame(self._mapping, columns=["from", "to"]).drop_duplicates(ignore_index=True)


class LigandReceptorNetwork(Network[GeneSymbol]):
    """
    A ligand-receptor network without weights. This is in essence a one to many mapping.

    Parameters
    ----------
    mapping : list or pandas.DataFrame or None
        list of tuples (from, to) or pandas dataframe with keys ("from", "to")
    filename : str or os.PathLike or None
        name of the file to read the network from

    Raises
    ------
    TypeError
        if the arguments have the wrong type, or a link in mapping isn't a tuple
    ValueError
        if neither mapping nor filename is provided, a link in mapping doesn't have 2 elements, or the dataframe
        doesn't have the "from" and "to" columns

    Attributes
    ----------
    _mapping : list
        list of tuples (from, to), sorted by "from"
    _index : dict
        index for the mapping

    Notes
    -----
    The network stores a copy of the links sorted by "from", so the list that is passed doesn't need to be sorted.
    """

    def get_ligands(self) -> set[GeneSymbol]:
        """
        Get all the ligands present in the network.

        Returns
        -------
        set
            set of ligands present in the network
        """
        return set(self.key_iter())

    def get_receptors(self) -> set[GeneSymbol]:
        """
        Get all the receptors present in the network.

        Returns
        -------
        set
            set of receptors present in the network
        """
        return {receptor for _, receptor in self._mapping}


class WeightedNetwork(Network[GeneSymbol]):
    """
    A ligand-receptor network with weighted links. This is in essence a one to many mapping.

    Parameters
    ----------
    mapping : list or pandas.DataFrame or None
        list of tuples (from, to, weight) or pandas dataframe with keys ("from", "to", "weight"); the network stores a
        copy sorted by "from"
    filename : str or os.PathLike or None
        name of the file to read the network from

    Raises
    ------
    TypeError
        if the arguments have the wrong type, a link in mapping isn't a tuple or a weight isn't a float
    ValueError
        if neither mapping nor filename is provided, a link in mapping doesn't have 3 elements, or the dataframe
        doesn't have the "from", "to" and "weight" columns

    Attributes
    ----------
    _mapping : list
        list of tuples (from, to, weight), sorted by "from"
    _index : dict
        index for the mapping
    """

    @overload
    def __init__(
        self, mapping: list[tuple[GeneSymbol, GeneSymbol, float]] | pd.DataFrame, filename: None = None
    ) -> None: ...

    @overload
    def __init__(self, mapping: None = None, *, filename: str | os.PathLike[str]) -> None: ...

    def __init__(
        self,
        mapping: list[tuple[GeneSymbol, GeneSymbol, float]] | pd.DataFrame | None = None,
        filename: str | os.PathLike[str] | None = None,
    ) -> None:
        self._mapping: list[tuple[GeneSymbol, GeneSymbol, float]]  # type: ignore[assignment] # correct, a weighted link has its weight as third element (Network's links have 2)
        if mapping is not None:
            mapping = _links_from_mapping(mapping, ["from", "to", "weight"])
            # a sorted copy (see Network)
            self._mapping = sorted(mapping, key=lambda x: x[0])
        elif filename is not None:
            if not isinstance(filename, (str, os.PathLike)):
                raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
            self._mapping = sorted(read_weighted_network(filename), key=lambda x: x[0])  # type: ignore[arg-type] # if filename is None then self._mapping has type list[tuple[str, str, float]]
        else:
            raise ValueError("either mapping or filename must be provided as arguments")
        self._index: dict[GeneSymbol, list[int]] = {}
        self._build_index()

    def __getitem__(self, key: GeneSymbol) -> dict[GeneSymbol, float]:  # type: ignore[override] # check class at runtime
        start, count = self._index[key]
        return dict(item[1:3] for item in self._mapping[start : start + count])

    def __iter__(self) -> Iterator[tuple[GeneSymbol, GeneSymbol, float]]:  # type: ignore[override] # check class at runtime
        return self._mapping.__iter__()

    def item_iter(self) -> Iterator[tuple[GeneSymbol, dict[GeneSymbol, float]]]:  # type: ignore[override] # check class at runtime
        """
        Iterates over the "from" values in the mapping along with the corresponding "to" values and link weights.

        Yields
        ------
        tuple
            the "from" values in the mapping and a dictionary which maps corresponding "to" values to the weight of the link
        """
        return ((key, self[key]) for key in self.key_iter())

    def get_ligands(self) -> set[GeneSymbol]:
        """
        Get all the ligands present in the network.

        Returns
        -------
        set
            set of ligands present in the network
        """
        return set(self.key_iter())

    def get_receptors(self) -> set[GeneSymbol]:
        """
        Get all the receptors present in the network.

        Returns
        -------
        set
            set of receptors present in the network
        """
        return {receptor for _, receptor, _ in self._mapping}

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the network to a dataframe

        Returns
        -------
        pandas.DataFrame
            the network as a dataframe (one row per link; for a duplicate link, the last weight is kept)
        """
        # built directly from the links (works for an empty network, keeps the order of the links)
        df = pd.DataFrame(self._mapping, columns=["from", "to", "weight"])
        return df.drop_duplicates(subset=["from", "to"], keep="last", ignore_index=True)
