# flake8: noqa

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import requests
import dask.array as da
import xarray as xr

from geowombat.core.stac import (
    STAC_CATALOGS,
    STAC_COLLECTIONS,
    STACCollections,
    STACCollectionURLNames,
    STACNames,
    open_stac,
    composite_stac,
    _Client,
    _download_worker,
    _is_hls,
    _open_stac_multiband_asset,
    _translate_hls_bands,
)

# Check if STAC dependencies are available
STAC_AVAILABLE = _Client is not None

CONNECTIVITY_TIMEOUT = 5  # seconds


class TestSTACConnectivity(unittest.TestCase):
    """Quick connectivity checks - always run with short timeout."""

    def _check_reachable(self, url):
        """Helper: GET *url* and accept 200 or 403 (rate-limited).

        Skips the test when the host is unreachable or times out.
        """
        try:
            response = requests.get(url, timeout=CONNECTIVITY_TIMEOUT)
        except requests.exceptions.RequestException as e:
            self.skipTest(f"STAC catalog unreachable: {e}")
        self.assertIn(
            response.status_code,
            (200, 403),
            f"Unexpected status {response.status_code} from {url}",
        )

    def test_element84_v0_reachable(self):
        """Verify Element84 v0 STAC catalog responds."""
        self._check_reachable(STAC_CATALOGS[STACNames.ELEMENT84_V0])

    def test_element84_v1_reachable(self):
        """Verify Element84 v1 STAC catalog responds."""
        self._check_reachable(STAC_CATALOGS[STACNames.ELEMENT84_V1])

    def test_microsoft_v1_reachable(self):
        """Verify Microsoft Planetary Computer responds."""
        self._check_reachable(STAC_CATALOGS[STACNames.MICROSOFT_V1])


def create_mock_data_array(
    shape=None,
    bands=['blue'],
    crs=8857,
    res=10.0,
    collection='sentinel_s2_l2a',
):
    """Create a mock xarray DataArray matching expected STAC output."""
    # Default shape based on bands length
    if shape is None:
        shape = (2, len(bands), 48, 64)
    data = da.random.random(shape, chunks=(1, 1, 32, 32))
    return xr.DataArray(
        data,
        dims=('time', 'band', 'y', 'x'),
        coords={
            'time': pd.date_range('2022-07-01', periods=shape[0]),
            'band': bands,
            'y': np.arange(shape[2]) * -res,
            'x': np.arange(shape[3]) * res,
        },
        attrs={
            'crs': f'EPSG:{crs}',
            'res': (res, res),
            'transform': (res, 0, 0, 0, -res, 0),
            '_FillValue': 32768,
            'resolution': res,
            'epsg': crs,
            'collection': collection,
        },
    )


class TestSTACCollectionRegistry(unittest.TestCase):
    """Test that STAC collections are properly registered."""

    def test_element84_v0_collections(self):
        """Verify Element84 v0 has expected collections."""
        self.assertIn(
            STACCollectionURLNames.SENTINEL_S2_L2A_COGS,
            STAC_COLLECTIONS[STACNames.ELEMENT84_V0],
        )

    def test_element84_v1_collections(self):
        """Verify Element84 v1 has expected collections."""
        expected = [
            STACCollectionURLNames.COP_DEM_GLO_30,
            STACCollectionURLNames.LANDSAT_C2_L2,
            STACCollectionURLNames.SENTINEL_S2_L2A,
            STACCollectionURLNames.SENTINEL_S2_L1C,
            STACCollectionURLNames.SENTINEL_S1_L1C,
            STACCollectionURLNames.NAIP,
        ]
        for collection in expected:
            self.assertIn(
                collection,
                STAC_COLLECTIONS[STACNames.ELEMENT84_V1],
            )

    def test_microsoft_v1_collections(self):
        """Verify Microsoft v1 has expected collections."""
        expected = [
            STACCollectionURLNames.COP_DEM_GLO_30,
            STACCollectionURLNames.LANDSAT_C2_L1,
            STACCollectionURLNames.LANDSAT_C2_L2,
            STACCollectionURLNames.SENTINEL_S2_L2A,
            STACCollectionURLNames.SENTINEL_S1_L1C,
            STACCollectionURLNames.LANDSAT_L8_C2_L2,
            STACCollectionURLNames.USDA_CDL,
            STACCollectionURLNames.IO_LULC,
        ]
        for collection in expected:
            self.assertIn(
                collection,
                STAC_COLLECTIONS[STACNames.MICROSOFT_V1],
            )


class TestSTACMocked(unittest.TestCase):
    """Mocked tests that don't depend on external APIs."""

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_open_stac_element84_mocked(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test open_stac with mocked Element84 catalog."""
        # Setup mock catalog
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog

        # Setup mock search results
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'test_item_1'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search

        # Setup mock pystac.ItemCollection
        mock_item_collection = MagicMock()
        mock_item_collection.__iter__ = lambda self: iter([mock_item])
        mock_pystac.ItemCollection.return_value = mock_item_collection

        # Setup mock stackstac output
        mock_data = create_mock_data_array()
        mock_stackstac.stack.return_value = mock_data

        # Call open_stac
        result, df = open_stac(
            stac_catalog='element84_v1',
            collection='sentinel_s2_l2a',
            bounds=(-86.6, 40.8, -86.5, 40.9),
            proj_bounds=(0, 0, 640, 480),
            epsg=8857,
            bands=['blue'],
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=10.0,
        )

        # Verify catalog was opened with correct URL
        mock_client_class.open.assert_called_once_with(
            STAC_CATALOGS[STACNames.ELEMENT84_V1]
        )
        # Verify search was performed
        mock_catalog.search.assert_called_once()
        # Verify stackstac.stack was called
        mock_stackstac.stack.assert_called_once()

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac.pc')
    @patch('geowombat.core.stac._Client')
    def test_open_stac_microsoft_mocked(
        self, mock_client_class, mock_pc, mock_stackstac
    ):
        """Test open_stac with mocked Microsoft catalog (includes pc.sign)."""
        # Setup mock catalog
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog

        # Setup mock search results
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'test_item_1'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search

        # Setup mock planetary_computer.sign
        mock_signed_items = MagicMock()
        mock_signed_items.__iter__ = lambda self: iter([mock_item])
        mock_pc.sign.return_value = mock_signed_items

        # Setup mock stackstac output
        mock_data = create_mock_data_array(
            bands=['red', 'nir08'], collection='landsat_c2_l2'
        )
        mock_stackstac.stack.return_value = mock_data

        # Call open_stac with Microsoft catalog
        result, df = open_stac(
            stac_catalog='microsoft_v1',
            collection='landsat_c2_l2',
            bounds=(-86.6, 40.8, -86.5, 40.9),
            proj_bounds=(0, 0, 640, 480),
            epsg=8857,
            bands=['red', 'nir08'],
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=10.0,
        )

        # Verify catalog was opened with correct URL
        mock_client_class.open.assert_called_once_with(
            STAC_CATALOGS[STACNames.MICROSOFT_V1]
        )
        # Verify pc.sign was called for Microsoft catalog
        mock_pc.sign.assert_called_once()
        # Verify stackstac.stack was called
        mock_stackstac.stack.assert_called_once()

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_open_stac_no_results(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test open_stac returns None when no items found."""
        # Setup mock catalog
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog

        # Setup mock search with no results
        mock_search = MagicMock()
        mock_search.items.return_value = []
        mock_catalog.search.return_value = mock_search

        # Call open_stac
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result, df = open_stac(
                stac_catalog='element84_v1',
                collection='sentinel_s2_l2a',
                bounds=(-86.6, 40.8, -86.5, 40.9),
                proj_bounds=(0, 0, 640, 480),
                epsg=8857,
                bands=['blue'],
                start_date='2022-07-01',
                end_date='2022-07-07',
                resolution=10.0,
            )

        # Verify None is returned when no items found
        self.assertIsNone(result)
        self.assertIsNone(df)

    def test_invalid_collection_raises_error(self):
        """Test that invalid collection name raises ValueError."""
        with self.assertRaises(ValueError):
            open_stac(
                stac_catalog='element84_v1',
                collection='invalid_collection_name',
                bounds=(-86.6, 40.8, -86.5, 40.9),
                start_date='2022-07-01',
                end_date='2022-07-07',
            )

    def test_missing_collection_raises_error(self):
        """Test that missing collection parameter raises NameError."""
        with self.assertRaises(NameError):
            open_stac(
                stac_catalog='element84_v1',
                bounds=(-86.6, 40.8, -86.5, 40.9),
                start_date='2022-07-01',
                end_date='2022-07-07',
            )


class TestSTACMasking(unittest.TestCase):
    """Tests for pixel-level masking in open_stac."""

    def _setup_mocks(
        self, mock_pystac, mock_client_class, mock_stackstac, mock_data
    ):
        """Common mock setup for open_stac tests."""
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'test_item'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search
        mock_item_collection = MagicMock()
        mock_item_collection.__iter__ = lambda self: iter(
            [mock_item]
        )
        mock_pystac.ItemCollection.return_value = (
            mock_item_collection
        )
        mock_stackstac.stack.return_value = mock_data

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_s2_scl_masking(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test mask_data=True for Sentinel-2 with SCL."""
        # SCL=4 (vegetation, good), SCL=9 (cloud high, bad)
        spectral = np.ones((2, 2, 16, 16), dtype=np.float32)
        scl = np.full(
            (2, 1, 16, 16), 4, dtype=np.float32
        )
        scl[:, :, 5:10, 5:10] = 9  # cloud patch
        all_data = da.from_array(
            np.concatenate([spectral, scl], axis=1)
        )
        mock_data = xr.DataArray(
            all_data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': pd.date_range('2022-07-01', periods=2),
                'band': ['blue', 'green', 'scl'],
                'y': np.arange(16) * -10.0,
                'x': np.arange(16) * 10.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (10.0, 10.0),
                'transform': (10.0, 0, 0, 0, -10.0, 0),
                'resolution': 10.0,
                'epsg': 32618,
                'collection': 'sentinel_s2_l2a',
            },
        )
        self._setup_mocks(
            mock_pystac, mock_client_class,
            mock_stackstac, mock_data,
        )

        result, df = open_stac(
            stac_catalog='element84_v1',
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 160, 160),
            epsg=32618,
            bands=['blue', 'green'],
            mask_data=True,
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=10.0,
        )

        # SCL band should be removed
        self.assertNotIn('scl', result.band.values)
        self.assertEqual(
            list(result.band.values), ['blue', 'green']
        )
        # Cloud pixels (SCL=9) should be NaN
        vals = result.values
        self.assertTrue(
            np.isnan(vals[0, :, 5:10, 5:10]).all()
        )
        # Clear pixels (SCL=4) should NOT be NaN
        self.assertFalse(
            np.isnan(vals[0, :, 0:3, 0:3]).all()
        )

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_s2_auto_injects_scl(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test that mask_data=True auto-adds scl band."""
        mock_data = create_mock_data_array(
            bands=['blue', 'green', 'scl'],
            collection='sentinel_s2_l2a',
        )
        self._setup_mocks(
            mock_pystac, mock_client_class,
            mock_stackstac, mock_data,
        )

        open_stac(
            stac_catalog='element84_v1',
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 160, 160),
            epsg=32618,
            bands=['blue', 'green'],
            mask_data=True,
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=10.0,
        )

        # stackstac.stack should have been called with
        # scl added to the band list
        call_args = mock_stackstac.stack.call_args
        assets = call_args[1].get('assets') or call_args[0][1]
        self.assertIn('scl', assets)

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac.pc')
    @patch('geowombat.core.stac._Client')
    def test_landsat_auto_injects_qa_pixel(
        self, mock_client_class, mock_pc, mock_stackstac
    ):
        """Test that mask_data=True auto-adds qa_pixel band
        for Landsat."""
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'test_item'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search
        mock_signed = MagicMock()
        mock_signed.__iter__ = lambda self: iter([mock_item])
        mock_pc.sign.return_value = mock_signed

        mock_data = create_mock_data_array(
            bands=['red', 'qa_pixel'],
            collection='landsat_c2_l2',
        )
        mock_stackstac.stack.return_value = mock_data

        open_stac(
            stac_catalog='microsoft_v1',
            collection='landsat_c2_l2',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 160, 160),
            epsg=32618,
            bands=['red'],
            mask_data=True,
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=30.0,
        )

        call_args = mock_stackstac.stack.call_args
        assets = call_args[1].get('assets') or call_args[0][1]
        self.assertIn('qa_pixel', assets)


class TestCompositeSTAC(unittest.TestCase):
    """Tests for composite_stac function."""

    @patch('geowombat.core.stac.open_stac')
    def test_monthly_composite(self, mock_open_stac):
        """Test composite_stac produces monthly medians."""
        times = pd.date_range('2022-01-01', periods=60, freq='3D')
        data = da.random.random(
            (len(times), 2, 16, 16), chunks=(10, 2, 16, 16)
        )
        mock_data = xr.DataArray(
            data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': times,
                'band': ['red', 'nir'],
                'y': np.arange(16) * -10.0,
                'x': np.arange(16) * 10.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (10.0, 10.0),
                'transform': (10.0, 0, 0, 0, -10.0, 0),
                'resolution': 10.0,
                'collection': 'sentinel_s2_l2a',
            },
        )
        mock_open_stac.return_value = (mock_data, pd.DataFrame())

        composite, df = composite_stac(
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red', 'nir'],
            start_date='2022-01-01',
            end_date='2022-06-30',
            frequency='MS',
        )

        # Should produce monthly composites
        self.assertGreater(composite.sizes['time'], 0)
        self.assertLessEqual(composite.sizes['time'], 7)
        # Dims should be (time, band, y, x)
        self.assertEqual(
            list(composite.dims), ['time', 'band', 'y', 'x']
        )
        # Attrs should be preserved
        self.assertEqual(composite.attrs['crs'], 'epsg:32618')
        self.assertIn('res', composite.attrs)
        self.assertIn('transform', composite.attrs)
        # open_stac called with mask_data=True, compute=False
        call_kwargs = mock_open_stac.call_args[1]
        self.assertTrue(call_kwargs['mask_data'])
        self.assertFalse(call_kwargs['compute'])

    @patch('geowombat.core.stac.open_stac')
    def test_composite_no_results(self, mock_open_stac):
        """Test composite_stac returns None when no data."""
        mock_open_stac.return_value = (None, None)

        result = composite_stac(
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red'],
            start_date='2022-01-01',
            end_date='2022-01-31',
        )

        self.assertEqual(result, (None, None))

    @patch('geowombat.core.stac.open_stac')
    def test_quarterly_frequency(self, mock_open_stac):
        """Test composite_stac with quarterly frequency."""
        times = pd.date_range(
            '2022-01-01', periods=120, freq='3D'
        )
        data = da.random.random(
            (len(times), 1, 8, 8), chunks=(30, 1, 8, 8)
        )
        mock_data = xr.DataArray(
            data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': times,
                'band': ['red'],
                'y': np.arange(8) * -10.0,
                'x': np.arange(8) * 10.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (10.0, 10.0),
                'transform': (10.0, 0, 0, 0, -10.0, 0),
                'resolution': 10.0,
                'collection': 'landsat_c2_l2',
            },
        )
        mock_open_stac.return_value = (mock_data, pd.DataFrame())

        composite, df = composite_stac(
            collection='landsat_c2_l2',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red'],
            start_date='2022-01-01',
            end_date='2022-12-31',
            frequency='QS',
        )

        # Quarterly: should have up to 5 quarters
        self.assertGreater(composite.sizes['time'], 0)
        self.assertLessEqual(composite.sizes['time'], 5)


class TestCompositeSTACParams(unittest.TestCase):
    """Tests for composite_stac frequency and agg parameters."""

    def test_invalid_frequency_raises_error(self):
        """Test that invalid frequency raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            composite_stac(
                collection='sentinel_s2_l2a',
                bounds=(-77.1, 38.85, -76.95, 38.95),
                bands=['red'],
                start_date='2022-01-01',
                end_date='2022-01-31',
                frequency='INVALID',
            )
        self.assertIn('Invalid frequency', str(ctx.exception))

    def test_invalid_agg_raises_error(self):
        """Test that invalid agg raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            composite_stac(
                collection='sentinel_s2_l2a',
                bounds=(-77.1, 38.85, -76.95, 38.95),
                bands=['red'],
                start_date='2022-01-01',
                end_date='2022-01-31',
                agg='percentile',
            )
        self.assertIn('Invalid agg', str(ctx.exception))

    @patch('geowombat.core.stac.open_stac')
    def test_agg_mean(self, mock_open_stac):
        """Test agg='mean' produces mean composites."""
        times = pd.date_range('2022-01-01', periods=60, freq='D')
        # Use fixed data so mean != median
        rng = np.random.RandomState(42)
        raw = rng.exponential(size=(len(times), 1, 4, 4))
        data = da.from_array(raw, chunks=(30, 1, 4, 4))
        mock_data = xr.DataArray(
            data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': times,
                'band': ['red'],
                'y': np.arange(4) * -10.0,
                'x': np.arange(4) * 10.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (10.0, 10.0),
                'transform': (10.0, 0, 0, 0, -10.0, 0),
                'collection': 'sentinel_s2_l2a',
            },
        )
        mock_open_stac.return_value = (mock_data, pd.DataFrame())

        comp_mean, _ = composite_stac(
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red'],
            start_date='2022-01-01',
            end_date='2022-02-28',
            frequency='MS',
            agg='mean',
        )

        mock_open_stac.return_value = (mock_data, pd.DataFrame())
        comp_median, _ = composite_stac(
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red'],
            start_date='2022-01-01',
            end_date='2022-02-28',
            frequency='MS',
            agg='median',
        )

        # mean and median of skewed data should differ
        self.assertFalse(
            np.allclose(comp_mean.values, comp_median.values),
            "mean and median composites should differ "
            "for skewed data",
        )

    @patch('geowombat.core.stac.open_stac')
    def test_multiplied_frequency(self, mock_open_stac):
        """Test multiplied frequency like '2MS' works."""
        times = pd.date_range(
            '2022-01-01', periods=180, freq='D'
        )
        data = da.random.random(
            (len(times), 1, 4, 4), chunks=(60, 1, 4, 4)
        )
        mock_data = xr.DataArray(
            data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': times,
                'band': ['red'],
                'y': np.arange(4) * -10.0,
                'x': np.arange(4) * 10.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (10.0, 10.0),
                'transform': (10.0, 0, 0, 0, -10.0, 0),
                'collection': 'sentinel_s2_l2a',
            },
        )
        mock_open_stac.return_value = (mock_data, pd.DataFrame())

        composite, _ = composite_stac(
            collection='sentinel_s2_l2a',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            bands=['red'],
            start_date='2022-01-01',
            end_date='2022-06-30',
            frequency='2MS',
        )

        # 6 months / 2 = 3 bimonthly periods
        self.assertGreater(composite.sizes['time'], 0)
        self.assertLessEqual(composite.sizes['time'], 4)


class TestSTACHLS(unittest.TestCase):
    """Tests for HLS (Harmonized Landsat Sentinel-2) support."""

    def setUp(self):
        """Patch .netrc check for all HLS tests."""
        mock_netrc = MagicMock()
        mock_netrc.exists.return_value = True
        mock_netrc.read_text.return_value = (
            'machine urs.earthdata.nasa.gov login x password x'
        )
        patcher = patch(
            'geowombat.core.stac._Path.home',
            return_value=MagicMock(
                **{'__truediv__': lambda self, x: mock_netrc}
            ),
        )
        self._netrc_patcher = patcher
        patcher.start()

    def tearDown(self):
        self._netrc_patcher.stop()

    def test_nasa_lp_cloud_collections(self):
        """Verify NASA LP CLOUD has expected HLS collections."""
        self.assertIn(
            STACCollectionURLNames.HLS_L30,
            STAC_COLLECTIONS[STACNames.NASA_LP_CLOUD],
        )
        self.assertIn(
            STACCollectionURLNames.HLS_S30,
            STAC_COLLECTIONS[STACNames.NASA_LP_CLOUD],
        )

    def test_nasa_lp_cloud_reachable(self):
        """Verify NASA CMR STAC catalog responds."""
        url = STAC_CATALOGS[STACNames.NASA_LP_CLOUD]
        try:
            response = requests.get(url, timeout=CONNECTIVITY_TIMEOUT)
        except requests.exceptions.RequestException as e:
            self.skipTest(f"STAC catalog unreachable: {e}")
        self.assertIn(
            response.status_code,
            (200, 403),
            f"Unexpected status {response.status_code} from {url}",
        )

    def test_is_hls_detection(self):
        """Test _is_hls correctly detects HLS collections."""
        self.assertTrue(_is_hls('hls_l30'))
        self.assertTrue(_is_hls('hls_s30'))
        self.assertFalse(_is_hls('landsat_c2_l2'))
        self.assertFalse(_is_hls('sentinel_s2_l2a'))

    def test_hls_l30_band_translation(self):
        """Test friendly band names translate to STAC keys for L30."""
        translated, reverse = _translate_hls_bands(
            ['red', 'green', 'blue', 'nir'], 'hls_l30'
        )
        self.assertEqual(translated, ['B04', 'B03', 'B02', 'B05'])
        self.assertEqual(reverse['B04'], 'red')
        self.assertEqual(reverse['B03'], 'green')
        self.assertEqual(reverse['B02'], 'blue')
        self.assertEqual(reverse['B05'], 'nir')

    def test_hls_s30_band_translation(self):
        """Test friendly band names translate to STAC keys for S30."""
        translated, reverse = _translate_hls_bands(
            ['red', 'green', 'blue', 'nir'], 'hls_s30'
        )
        self.assertEqual(translated, ['B04', 'B03', 'B02', 'B8A'])
        self.assertEqual(reverse['B04'], 'red')
        self.assertEqual(reverse['B8A'], 'nir')

    def test_hls_raw_band_names_passthrough(self):
        """Test raw STAC keys pass through untranslated."""
        translated, reverse = _translate_hls_bands(
            ['B02', 'B03', 'B04'], 'hls_l30'
        )
        self.assertEqual(translated, ['B02', 'B03', 'B04'])
        self.assertEqual(reverse, {})

    def test_missing_netrc_raises_error(self):
        """Test that missing .netrc raises PermissionError."""
        self._netrc_patcher.stop()
        mock_netrc = MagicMock()
        mock_netrc.exists.return_value = False
        with patch(
            'geowombat.core.stac._Path.home',
            return_value=MagicMock(
                **{'__truediv__': lambda self, x: mock_netrc}
            ),
        ):
            with self.assertRaises(PermissionError) as ctx:
                open_stac(
                    stac_catalog='nasa_lp_cloud',
                    collection='hls_l30',
                    bounds=(-77.1, 38.85, -76.95, 38.95),
                    bands=['red'],
                    start_date='2022-07-01',
                    end_date='2022-07-07',
                )
            self.assertIn('~/.netrc', str(ctx.exception))
            self.assertIn(
                'urs.earthdata.nasa.gov', str(ctx.exception)
            )
        self._netrc_patcher.start()

    def test_hls_collection_url_names(self):
        """Test HLS URL names match NASA CMR collection IDs."""
        self.assertEqual(
            str(STACCollectionURLNames.HLS_L30), 'HLSL30.v2.0'
        )
        self.assertEqual(
            str(STACCollectionURLNames.HLS_S30), 'HLSS30.v2.0'
        )

    def _setup_mocks(
        self, mock_pystac, mock_client_class, mock_stackstac,
        mock_data,
    ):
        """Common mock setup for HLS open_stac tests."""
        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'HLS.L30.T18SUJ.2022185.v2.0'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search
        mock_item_collection = MagicMock()
        mock_item_collection.__iter__ = lambda self: iter(
            [mock_item]
        )
        mock_pystac.ItemCollection.return_value = (
            mock_item_collection
        )
        mock_stackstac.stack.return_value = mock_data
        mock_stackstac.DEFAULT_GDAL_ENV = MagicMock()
        mock_stackstac.DEFAULT_GDAL_ENV.updated.return_value = (
            'mocked_gdal_env'
        )

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_open_stac_hls_l30_mocked(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test open_stac with mocked NASA HLS L30 catalog."""
        mock_data = create_mock_data_array(
            bands=['red', 'green', 'blue'],
            res=30.0,
            collection='hls_l30',
        )
        self._setup_mocks(
            mock_pystac, mock_client_class,
            mock_stackstac, mock_data,
        )

        result, df = open_stac(
            stac_catalog='nasa_lp_cloud',
            collection='hls_l30',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 640, 480),
            epsg=32618,
            bands=['red', 'green', 'blue'],
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=30.0,
        )

        # Verify catalog was opened with NASA URL
        mock_client_class.open.assert_called_once_with(
            STAC_CATALOGS[STACNames.NASA_LP_CLOUD]
        )
        mock_stackstac.stack.assert_called_once()
        # Verify bands were translated to STAC keys
        call_kwargs = mock_stackstac.stack.call_args[1]
        self.assertEqual(
            call_kwargs['assets'], ['B04', 'B03', 'B02']
        )
        # Verify GDAL env was set for NASA auth
        self.assertIn('gdal_env', call_kwargs)

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_hls_auto_injects_fmask(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test mask_data=True auto-adds Fmask band for HLS."""
        mock_data = create_mock_data_array(
            bands=['red', 'Fmask'],
            res=30.0,
            collection='hls_l30',
        )
        self._setup_mocks(
            mock_pystac, mock_client_class,
            mock_stackstac, mock_data,
        )

        open_stac(
            stac_catalog='nasa_lp_cloud',
            collection='hls_l30',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 160, 160),
            epsg=32618,
            bands=['red'],
            mask_data=True,
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=30.0,
        )

        call_kwargs = mock_stackstac.stack.call_args[1]
        assets = call_kwargs['assets']
        self.assertIn('Fmask', assets)

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_hls_fmask_masking(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test Fmask-based cloud masking for HLS."""
        # Create data with spectral band + Fmask
        spectral = np.ones((2, 1, 16, 16), dtype=np.float32)
        # Fmask: 0=clear, 2=cloud (bit 1 set)
        fmask = np.zeros((2, 1, 16, 16), dtype=np.float32)
        fmask[:, :, 5:10, 5:10] = 2  # cloud (bit 1)
        all_data = da.from_array(
            np.concatenate([spectral, fmask], axis=1)
        )
        mock_data = xr.DataArray(
            all_data,
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': pd.date_range('2022-07-01', periods=2),
                'band': ['red', 'Fmask'],
                'y': np.arange(16) * -30.0,
                'x': np.arange(16) * 30.0,
            },
            attrs={
                'crs': 'epsg:32618',
                'res': (30.0, 30.0),
                'transform': (30.0, 0, 0, 0, -30.0, 0),
                'resolution': 30.0,
                'epsg': 32618,
                'collection': 'hls_l30',
            },
        )
        self._setup_mocks(
            mock_pystac, mock_client_class,
            mock_stackstac, mock_data,
        )

        result, df = open_stac(
            stac_catalog='nasa_lp_cloud',
            collection='hls_l30',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 480, 480),
            epsg=32618,
            bands=['red'],
            mask_data=True,
            start_date='2022-07-01',
            end_date='2022-07-07',
            resolution=30.0,
        )

        # Fmask band should be removed
        self.assertNotIn('Fmask', result.band.values)
        # Cloud pixels (Fmask=2, bit 1 set) should be NaN
        vals = result.values
        self.assertTrue(
            np.isnan(vals[0, :, 5:10, 5:10]).all()
        )
        # Clear pixels (Fmask=0) should NOT be NaN
        self.assertFalse(
            np.isnan(vals[0, :, 0:3, 0:3]).all()
        )

    def test_composite_hls_rejects_sensor_specific_bands(self):
        """Test collection='hls' rejects L30/S30-only bands."""
        with self.assertRaises(ValueError) as ctx:
            composite_stac(
                collection='hls',
                bounds=(-77.1, 38.85, -76.95, 38.95),
                bands=['red', 'rededge1'],
                start_date='2022-07-01',
                end_date='2022-07-31',
                resolution=30.0,
            )
        self.assertIn('rededge1', str(ctx.exception))

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_composite_hls_combined_mocked(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test composite_stac with collection='hls' merges L30+S30."""
        # Include Fmask band (all zeros = clear) since
        # composite_stac uses mask_data=True
        mock_l30 = create_mock_data_array(
            shape=(2, 3, 16, 16),
            bands=['red', 'green', 'Fmask'],
            res=30.0,
            collection='hls_l30',
        )
        mock_s30 = xr.DataArray(
            da.random.random(
                (3, 3, 16, 16), chunks=(1, 1, 16, 16)
            ),
            dims=('time', 'band', 'y', 'x'),
            coords={
                'time': pd.date_range('2022-07-05', periods=3),
                'band': ['red', 'green', 'Fmask'],
                'y': mock_l30.y.values,
                'x': mock_l30.x.values,
            },
            attrs=mock_l30.attrs.copy(),
        )
        mock_s30.attrs['collection'] = 'hls_s30'

        # stackstac.stack returns L30 on first call, S30 on second
        mock_stackstac.stack = MagicMock(
            side_effect=[mock_l30, mock_s30]
        )
        mock_stackstac.DEFAULT_GDAL_ENV = MagicMock()
        mock_stackstac.DEFAULT_GDAL_ENV.updated.return_value = (
            'mocked_gdal_env'
        )

        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog
        mock_search = MagicMock()
        mock_item = MagicMock()
        mock_item.id = 'HLS.L30.T18SUJ.2022185.v2.0'
        mock_search.items.return_value = [mock_item]
        mock_catalog.search.return_value = mock_search
        mock_item_collection = MagicMock()
        mock_item_collection.__iter__ = lambda self: iter(
            [mock_item]
        )
        mock_pystac.ItemCollection.return_value = (
            mock_item_collection
        )

        result, df = composite_stac(
            collection='hls',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 480, 480),
            epsg=32618,
            bands=['red', 'green'],
            start_date='2022-07-01',
            end_date='2022-07-31',
            resolution=30.0,
            frequency='MS',
            compute=False,
        )

        self.assertIsNotNone(result)
        # stackstac.stack should be called twice (L30 + S30)
        self.assertEqual(mock_stackstac.stack.call_count, 2)
        # Fmask should be stripped; result has spectral bands only
        self.assertIn('red', result.band.values)
        self.assertIn('green', result.band.values)
        self.assertNotIn('Fmask', result.band.values)

    @patch('geowombat.core.stac.stackstac')
    @patch('geowombat.core.stac._Client')
    @patch('geowombat.core.stac.pystac')
    def test_composite_hls_single_sensor_no_data(
        self, mock_pystac, mock_client_class, mock_stackstac
    ):
        """Test composite_stac('hls') works when one sensor has
        no data."""
        mock_l30 = create_mock_data_array(
            shape=(2, 3, 16, 16),
            bands=['red', 'green', 'Fmask'],
            res=30.0,
            collection='hls_l30',
        )

        # First call (L30) returns data, second (S30) returns
        # empty search
        mock_stackstac.DEFAULT_GDAL_ENV = MagicMock()
        mock_stackstac.DEFAULT_GDAL_ENV.updated.return_value = (
            'mocked_gdal_env'
        )

        mock_catalog = MagicMock()
        mock_client_class.open.return_value = mock_catalog

        # First search returns items, second returns empty
        mock_item = MagicMock()
        mock_item.id = 'HLS.L30.T18SUJ.2022185.v2.0'
        mock_search_with_items = MagicMock()
        mock_search_with_items.items.return_value = [mock_item]
        mock_search_empty = MagicMock()
        mock_search_empty.items.return_value = []

        mock_catalog.search = MagicMock(
            side_effect=[
                mock_search_with_items,
                mock_search_empty,
            ]
        )

        mock_item_collection = MagicMock()
        mock_item_collection.__iter__ = lambda self: iter(
            [mock_item]
        )
        mock_pystac.ItemCollection.return_value = (
            mock_item_collection
        )
        mock_stackstac.stack.return_value = mock_l30

        result, df = composite_stac(
            collection='hls',
            bounds=(-77.1, 38.85, -76.95, 38.95),
            proj_bounds=(0, 0, 480, 480),
            epsg=32618,
            bands=['red', 'green'],
            start_date='2022-07-01',
            end_date='2022-07-31',
            resolution=30.0,
            frequency='MS',
            compute=False,
        )

        # Should still return a valid composite from L30 only
        self.assertIsNotNone(result)
        self.assertIn('red', result.band.values)


class TestNAIPMultibandAssetKey(unittest.TestCase):
    """Regression tests for the NAIP fast path.

    NAIP packs RGB+NIR into a single multi-band COG under the
    ``'image'`` asset key — there are no per-band assets. A previous
    bug derived the asset key from ``bands[0]`` (e.g. ``'red'``),
    which raised ``KeyError`` against any real NAIP item.
    """

    @staticmethod
    def _make_naip_item(href='https://example.test/naip/scene.tif'):
        """Build a mock STAC item whose .assets matches real NAIP layout."""
        asset = MagicMock()
        asset.href = href
        item = MagicMock()
        # Use a real dict so unknown keys raise KeyError (the bug we're
        # guarding against). A MagicMock dict would silently invent keys.
        item.assets = {'image': asset}
        item.id = 'naip-test'
        item.geometry = {
            'type': 'Polygon',
            'coordinates': [[
                [-86.6, 40.8], [-86.5, 40.8],
                [-86.5, 40.9], [-86.6, 40.9],
                [-86.6, 40.8],
            ]],
        }
        item.properties = {'datetime': '2022-07-01T00:00:00Z'}
        return item

    def _run_with_bands(self, bands):
        """Invoke the NAIP fast path with the given bands list.

        Returns the URLs the function attempted to open so the test
        can assert which asset key was used.
        """
        item = self._make_naip_item()
        captured_urls = []

        # rasterio.open(urls[0]) is only used to discover the CRS.
        ds_mock = MagicMock()
        ds_mock.crs.to_epsg.return_value = 26917
        ds_mock.__enter__.return_value = ds_mock
        ds_mock.__exit__.return_value = False

        def fake_rio_open(url, *a, **kw):
            captured_urls.append(url)
            return ds_mock

        # gw.open(urls, mosaic=True) returns a context manager yielding
        # an xarray-like that .compute()s to numpy.
        src_mock = MagicMock()
        src_mock.compute.return_value = np.zeros((4, 1, 1))
        gw_open_ctx = MagicMock()
        gw_open_ctx.__enter__.return_value = src_mock
        gw_open_ctx.__exit__.return_value = False

        def fake_gw_open(urls, *a, **kw):
            if isinstance(urls, list):
                captured_urls.extend(urls)
            else:
                captured_urls.append(urls)
            return gw_open_ctx

        with patch('rasterio.open', side_effect=fake_rio_open), \
             patch(
                 'geowombat.core.api.open',
                 side_effect=fake_gw_open,
             ):
            data, df = _open_stac_multiband_asset(
                items=[item],
                bounds=(-86.6, 40.8, -86.5, 40.9),
                epsg=None,
                resolution=None,
                bands=bands,
                compute=True,
            )
        return captured_urls, df

    def test_band_names_do_not_become_asset_keys(self):
        """bands=['red','green','blue'] must NOT KeyError on NAIP.

        Pre-fix code did `item.assets[bands[0]]` -> KeyError('red').
        """
        urls, df = self._run_with_bands(['red', 'green', 'blue'])
        # Every captured URL must be the NAIP 'image' asset href,
        # never a band-name lookup attempt.
        self.assertTrue(urls, "expected at least one URL to be opened")
        for url in urls:
            self.assertEqual(url, 'https://example.test/naip/scene.tif')
        # And the returned GeoDataFrame should carry the item geometry.
        self.assertEqual(len(df), 1)

    def test_no_bands_uses_image_asset(self):
        """Default (bands=None) still uses the 'image' asset key."""
        urls, _ = self._run_with_bands(None)
        for url in urls:
            self.assertEqual(url, 'https://example.test/naip/scene.tif')

    def test_empty_bands_list_uses_image_asset(self):
        """bands=[] previously fell through to 'image'; keep that.

        This pins the behavior so future refactors don't regress to
        ``asset_key = bands[0]`` against an empty list (IndexError).
        """
        urls, _ = self._run_with_bands([])
        for url in urls:
            self.assertEqual(url, 'https://example.test/naip/scene.tif')


@unittest.skipUnless(STAC_AVAILABLE, "STAC dependencies not installed")
class TestDownloadWorkerPaths(unittest.TestCase):
    """Server-supplied names must not escape ``out_path`` (GH #385)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out_path = self.root / 'a' / 'downloads'
        self.out_path.mkdir(parents=True)

    def _download(self, item_id, href='https://example.test/LC08_MTL.txt'):
        """Run the worker, writing a stub file in place of the download."""
        item = MagicMock()
        item.id = item_id
        item.assets = {'mtl': MagicMock()}
        item.assets['mtl'].to_dict.return_value = {'href': href}

        with patch(
            'geowombat.core.stac.wget.download',
            side_effect=lambda url, out, bar=None: Path(out).write_text('x'),
        ):
            return _download_worker(item, 'mtl', self.out_path)

    def _assert_contained(self, result):
        written = [p for p in self.root.rglob('*') if p.is_file()]
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0].parent, self.out_path)
        self.assertEqual(Path(result['mtl']), written[0])

    def test_normal_id_keeps_file_name(self):
        item_id = 'LC08_L2SP_042034_20240101_02_T1'
        result = self._download(item_id)
        self.assertEqual(
            result,
            {
                'id': item_id,
                'mtl': str(self.out_path / f'{item_id}_LC08_MTL.txt'),
            },
        )

    def test_parent_traversal_id_is_contained(self):
        result = self._download('../evil')
        self._assert_contained(result)
        # The caller matches results to items by the original id
        self.assertEqual(result['id'], '../evil')

    def test_absolute_id_is_contained(self):
        self._assert_contained(self._download(str(self.root / 'evil')))

    def test_backslashes_are_replaced(self):
        """Backslashes are path separators on Windows."""
        result = self._download(
            '..\\evil', href='https://example.test/..\\..\\job'
        )
        self._assert_contained(result)
        self.assertNotIn('\\', Path(result['mtl']).name)


if __name__ == '__main__':
    unittest.main()
