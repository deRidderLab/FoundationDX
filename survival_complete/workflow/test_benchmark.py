from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark


class LauncherTests(unittest.TestCase):

    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_partition_and_dependency_graph(self):
        self.jobs, self.settings = benchmark.inputs(benchmark.WORKFLOW / 'config')
        graph = {stage.name: stage for stage in benchmark.stages(self.jobs, self.settings)}
        self.assertEqual(
            {name: (len(graph[name].indices), graph[name].concurrent) for name in
             ('fits_small', 'fits_large', 'raw_pilots', 'raw_fits')},
            {'fits_small': (276, 8), 'fits_large': (66, 3), 'raw_pilots': (4, 20), 'raw_fits': (37, 20)})
        self.assertEqual(sorted(i for stage in graph.values() for i in stage.indices), list(range(383)))
        self.assertEqual(graph['raw_pilots'].indices, (12, 159, 375, 380))
        self.assertEqual(graph['raw_fits'].depends, ('raw_pilots',))
        self.assertEqual(graph['fits_small'].depends, ('smoke_small',))
        self.assertEqual(graph['fits_large'].depends, ('smoke_large',))
        self.assertEqual(set(graph['collect'].depends),
                         {'prepare', 'raw_pilots', 'raw_fits', 'fits_small', 'fits_large'})
        run = benchmark.run_directory('test-graph')
        command = benchmark.command(run, graph['raw_fits'], {'raw_pilots': '9123'}, self.settings)
        self.assertIn('--dependency=afterok:9123', command)
        self.assertIn('--partition=cpu', command)
        self.assertTrue(any(x.startswith('--array=') and x.endswith('%20') for x in command))
        self.assertFalse(any(x.startswith('--gres=') for x in command))

    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_resume_stages_check_inputs_and_previously_finished_pilots(self):
        self.jobs, self.settings = benchmark.inputs(benchmark.WORKFLOW / 'config')
        graph = {stage.name: stage for stage in benchmark.stages(self.jobs, self.settings, [13, 275])}
        self.assertNotIn('raw_pilots', graph)
        self.assertNotIn('fits_small', graph)
        self.assertEqual(graph['raw_fits'].depends, ('prepare',))
        self.assertEqual(graph['raw_fits'].indices, (13,))
        self.assertEqual(graph['fits_large'].indices, (275,))
        self.assertIn('prepare', graph['collect'].depends)

    def test_dry_run_does_not_materialize_or_submit(self):
        args = SimpleNamespace(run_id='consolidation-dry-run-test', submit=False, resume=False)
        destination = benchmark.run_directory(args.run_id)
        self.assertFalse(destination.exists())
        with patch.object(benchmark, 'snapshot', side_effect=AssertionError('created a run')), \
                patch.object(benchmark.subprocess, 'check_output', side_effect=AssertionError('called Slurm')), \
                redirect_stdout(io.StringIO()) as output:
            benchmark.train(args)
        self.assertEqual(len(output.getvalue().splitlines()), 8)
        self.assertFalse(destination.exists())

    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_transfer_uses_eight_shared_corrections_and_thirty_fit_jobs(self):
        jobs, settings = benchmark.template_inputs('tcga-external')
        graph = {stage.name: stage for stage in benchmark.stages(jobs, settings)}
        self.assertEqual(graph['combat'].indices, tuple(range(8)))
        self.assertEqual(graph['combat'].depends, ('prepare',))
        self.assertEqual(graph['combat'].concurrent, 4)
        self.assertEqual(graph['smoke_small'].depends, ('combat',))
        self.assertEqual(graph['smoke_large'].depends, ('combat',))
        self.assertEqual(graph['raw_fits'].depends, ('combat',))
        self.assertNotIn('raw_pilots', graph)
        fit_stages = [graph[name] for name in ('fits_small', 'fits_large', 'raw_fits')]
        self.assertEqual([(len(s.indices), s.concurrent) for s in fit_stages], [(18, 8), (6, 3), (6, 20)])
        self.assertEqual(sorted(i for s in fit_stages for i in s.indices), list(range(30)))
        self.assertEqual(sum(len(job['heads']) for job in jobs), 60)
        self.assertTrue(all(job['branch'] == 'external' and job['scoring_routes'] == [job['route']] for job in jobs))
        self.assertEqual(set(graph['collect'].depends), {'prepare', 'combat', 'fits_small', 'fits_large', 'raw_fits'})

    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_transfer_resume_keeps_preparation_gate_and_skips_complete_slots(self):
        jobs, settings = benchmark.template_inputs('tcga-external')
        graph = {stage.name: stage for stage in benchmark.stages(jobs, settings, [7], [1])}
        self.assertEqual(set(graph), {'prepare', 'combat', 'raw_fits', 'collect'})
        self.assertEqual(graph['combat'].indices, (1,))
        self.assertEqual(graph['raw_fits'].indices, (7,))
        self.assertEqual(graph['raw_fits'].depends, ('combat',))
        self.assertEqual([stage.name for stage in benchmark.stages(jobs, settings, [], [])], ['prepare', 'collect'])

    def test_reject_path_based_run_ids(self):
        for value in ('../escape', '/tmp/escape', '.', 'with space'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    benchmark.run_directory(value)

    @unittest.skipUnless((benchmark.WORKFLOW / 'config/jobs.json').is_file(), 'requires the protected job roster')
    def test_partial_submission_records_job_ids_and_resumes_after_terminal_state(self):
        args = SimpleNamespace(run_id='partial-submit', submit=True, resume=False)
        with tempfile.TemporaryDirectory(dir=benchmark.WORKFLOW) as temp:
            root = Path(temp)
            (root / 'provenance').mkdir()
            benchmark.atomic_json(root / 'provenance/release.json', {'status': 'complete'})
            files = {f'config/{name}.json': benchmark.WORKFLOW / 'config' / f'{name}.json'
                     for name in ('jobs', 'run')}
            accepted = []
            fail = True

            def scheduler(command, *, text):
                if command[0] == 'squeue':
                    return ''
                if command[0] == 'sacct':
                    self.assertEqual(command[2], '9100')
                    return '9100|COMPLETED\n'
                if fail and command[-1] == 'smoke':
                    raise subprocess.CalledProcessError(1, command)
                job_id = str(9100 + len(accepted))
                accepted.append((job_id, command))
                return job_id + ';test-cluster\n'

            with patch.object(benchmark, 'ROOT', root), patch.object(benchmark, 'source_files', return_value=files), \
                    patch.object(benchmark.subprocess, 'check_output', side_effect=scheduler), redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    benchmark.train(args)
                run = benchmark.run_directory(args.run_id)
                receipt = run / 'provenance/submission.json'
                self.assertEqual(benchmark.read(receipt)['attempts'][0]['jobs'], {'prepare': '9100'})
                before = benchmark.check_seal(run)
                fail = False
                benchmark.train(SimpleNamespace(run_id=args.run_id, submit=True, resume=True))
                self.assertEqual(benchmark.check_seal(run), before)
            attempts = benchmark.read(receipt)['attempts']
            self.assertEqual(attempts[0]['status'], 'submitting')
            self.assertEqual(attempts[1]['status'], 'submitted')
            self.assertIn('--dependency=afterok:9101', accepted[2][1])
            self.assertEqual(len(attempts[1]['jobs']), 8)


if __name__ == '__main__':
    unittest.main()
