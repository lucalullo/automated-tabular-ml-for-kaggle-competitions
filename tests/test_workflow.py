"""Synthetic regression tests of the exact helper cells in the revised notebook.
No Kaggle inputs, competition submission, network, Optuna or custom models are used.
"""
import ast
import csv
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

NOTEBOOK = Path(__file__).resolve().parents[1] / 'automated-tabular-ml-for-kaggle-competitions-revised.ipynb'
SCOPE = globals().copy()
SCOPE['combinations'] = itertools.combinations
for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']:
    if 'workflow-helpers' in cell.get('metadata', {}).get('tags', []):
        tree = ast.parse(''.join(cell['source']))
        assert all(isinstance(node, ast.FunctionDef) for node in tree.body)
        exec(compile(tree, str(NOTEBOOK), 'exec'), SCOPE)
resolve_dataset = SCOPE['resolve_dataset']
load_dataset = SCOPE['load_dataset']
read_csv_checked = SCOPE['read_csv_checked']
analyze_features = SCOPE['analyze_features']
detect_task = SCOPE['detect_task']
select_metric = SCOPE['select_metric']
prepare_data = SCOPE['prepare_data']
build_cv = SCOPE['build_cv']
make_tuning_data = SCOPE['make_tuning_data']
transform_features = SCOPE['transform_features']
predict_for_task = SCOPE['predict_for_task']
validate_model = SCOPE['validate_model']
create_submission = SCOPE['create_submission']


class DatasetTests(unittest.TestCase):
    def test_discovery_uses_same_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('a', 'b', 'c'):
                (root / name).mkdir()
            (root / 'a/train.csv').touch()
            (root / 'b/test.csv').touch()
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                resolve_dataset(root)
            for name in ('train.csv', 'test.csv'):
                (root / 'c' / name).touch()
            self.assertEqual(resolve_dataset(root), (root/'c/train.csv', root/'c/test.csv', None))
            (root/'a/test.csv').touch()
            with self.assertRaisesRegex(ValueError, 'found 2'):
                resolve_dataset(root)
            self.assertEqual(resolve_dataset(root, root/'c')[0], root/'c/train.csv')

    def test_duplicate_csv_header_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'data.csv'
            p.write_text('id,x,x\n1,2,3\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                read_csv_checked(p)

    def test_valid_dataset_and_bad_template_length(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'train.csv').write_text('id,x,y\n1,0,No\n2,1,Yes\n')
            (p/'test.csv').write_text('id,x\n3,2\n')
            (p/'sample_submission.csv').write_text('id,y\n3,0\n')
            self.assertEqual(load_dataset(p,p,'y')[0].shape,(2,3))
            (p/'sample_submission.csv').write_text('id,y\n3,0\n4,0\n')
            with self.assertRaisesRegex(ValueError, 'same number'):
                load_dataset(p,p,'y')

    def test_schema_and_ids(self):
        a = pd.DataFrame({'id':[1,2], 'x':[4,5], 'y':['No','Yes']})
        b = pd.DataFrame({'x':[6,7], 'id':[3,4]})
        self.assertEqual(list(analyze_features(a,b,'y')['X_test']), ['x'])
        with self.assertRaisesRegex(ValueError,'mismatch'):
            analyze_features(a,b.rename(columns={'x':'z'}),'y',['id'])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            analyze_features(a,b.assign(id=[3,3]),'y',['id'])


class FoldTests(unittest.TestCase):
    def test_missing_labels_removed_before_folds(self):
        labels = pd.Series(['A','A','B','B',None]); x = pd.DataFrame({'x':range(5)})
        a, b, y, enc = prepare_data(x, x.iloc[:2], labels, 'binary')
        self.assertEqual(len(a),4)
        self.assertEqual(build_cv('binary',y,5).n_splits,2)
        self.assertEqual(list(enc.classes_),['A','B'])

    def test_rare_class_and_invalid_folds(self):
        with self.assertRaisesRegex(ValueError,'per class'):
            build_cv('binary',pd.Series([0,0,1]),5)
        with self.assertRaisesRegex(ValueError,'two valid'):
            build_cv('regression',pd.Series([1.]),5)
        with self.assertRaisesRegex(ValueError,'two folds'):
            build_cv('binary',pd.Series([0,0,1,1]),1)

    def test_tuning_preserves_rare_class_deterministically(self):
        y = pd.Series([0]*98+[1]*2); x = pd.DataFrame({'x':range(100)})
        a,b = make_tuning_data(x,y,'binary',max_rows=10)
        c,d = make_tuning_data(x,y,'binary',max_rows=10)
        self.assertTrue(a.equals(c) and b.equals(d))
        self.assertEqual(b.value_counts()[1],2)
        self.assertEqual(build_cv('binary',b,3).n_splits,2)
        with self.assertRaisesRegex(ValueError,'preserve'):
            make_tuning_data(x,y,'binary',max_rows=3)

    def test_task_and_metric_compatibility(self):
        self.assertEqual(detect_task(pd.Series(['A','B','A'])), 'binary')
        self.assertEqual(select_metric('multiclass'), 'roc_auc_ovr_macro')
        with self.assertRaisesRegex(ValueError,'class count'):
            detect_task(pd.Series([1,1]), 'binary')
        with self.assertRaisesRegex(ValueError,'incompatible'):
            select_metric('regression','accuracy')

    def test_feature_transform_uses_train_only(self):
        a = pd.DataFrame({'x':[1.,2.,3.,4.,5.], 'b':[2.,1.,3.,5.,4.], 'constant':[1]*5})
        b = pd.DataFrame({'x':[10.,11.], 'b':[3.,0.], 'constant':[99,100]})
        x,v = transform_features(a,b,'engineered')
        self.assertNotIn('constant',x)
        self.assertEqual(list(x),list(v))
        self.assertTrue('x_ratio_b' in x)
        self.assertTrue(pd.isna(v.loc[1,'x_ratio_b']))
        self.assertEqual(x.shape[1],5)

    def test_binary_and_multiclass_oof_with_reference_estimator(self):
        x = pd.DataFrame({'x':np.arange(24), 'z':np.arange(24)%5})
        for k, task, metric in [(2,'binary','roc_auc'),(3,'multiclass','roc_auc_ovr_macro')]:
            y = pd.Series(np.arange(24)%k)
            score,oof = validate_model(lambda: make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(max_iter=500)),x,y,build_cv(task,y,3),task,metric,'engineered',k)
            self.assertTrue(np.isfinite(oof).all())
            self.assertEqual(oof.shape,(24,) if k==2 else (24,k))
            self.assertTrue(0 <= score['oof_score'] <= 1)

    def test_regression_oof_with_reference_estimator(self):
        x = pd.DataFrame({'x':np.arange(12)})
        y = pd.Series(2*x.x + 3.)
        score,oof = validate_model(LinearRegression,x,y,build_cv('regression',y,3),'regression','rmse','original')
        self.assertEqual(oof.shape,(12,))
        self.assertAlmostEqual(score['oof_score'],0,places=10)

    def test_oof_repeated_or_incomplete_validation_rejected(self):
        class Incomplete:
            def split(self,X,y):
                yield np.array([0,1,2,3]),np.array([4,5])
        x=pd.DataFrame({'x':range(6)});y=pd.Series([0,1,0,1,0,1])
        with self.assertRaisesRegex(ValueError,'cover'):
            validate_model(LogisticRegression,x,y,Incomplete(),'binary','accuracy','original',2)

    def test_prediction_columns_aligned_and_invalid_rejected(self):
        class Model:
            classes_ = np.array([1,0])
            def predict_proba(self,X):return np.array([[.9,.1],[.2,.8]])
        x=pd.DataFrame({'x':[1,2]})
        np.testing.assert_allclose(predict_for_task(Model(),x,'binary',2),[.9,.2])
        Model.classes_=np.array([0,2])
        with self.assertRaisesRegex(ValueError,'classes_'):
            predict_for_task(Model(),x,'binary',2)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.test=pd.DataFrame({'id':[1,2]});self.enc=LabelEncoder().fit(['No','Yes']);self.multi=LabelEncoder().fit(['a','b','c'])

    def test_original_binary_case(self):
        template=pd.DataFrame({'id':[1,2],'attrition':[0.,0.]})
        result=create_submission([.2,.9],self.test,template,'attrition','binary','roc_auc',self.enc,['id'])
        np.testing.assert_allclose(result.attrition,[.2,.9]);self.assertEqual(list(result),list(template))

    def test_binary_accuracy_without_sample_decodes_labels(self):
        result=create_submission([.2,.9],self.test,None,'target','binary','accuracy',self.enc,['id'])
        self.assertEqual(result.target.tolist(),['No','Yes'])

    def test_multiclass_without_sample_labels_and_probabilities(self):
        pred=[[.8,.1,.1],[.05,.05,.9]]
        labels=create_submission(pred,self.test,None,'target','multiclass','accuracy',self.multi,['id'])
        self.assertEqual(labels.target.tolist(),['a','c'])
        probs=create_submission(pred,self.test,None,'target','multiclass','roc_auc_ovr_macro',self.multi,['id'])
        self.assertEqual(list(probs),['id','a','b','c'])
        np.testing.assert_allclose(probs[['a','b','c']],pred)

    def test_shuffled_identifiers(self):
        template=pd.DataFrame({'id':[2,1],'target':[0.,0.]})
        r=create_submission([.1,.9],self.test,template,'target','binary','roc_auc',self.enc,['id'])
        self.assertEqual(r.target.tolist(),[.9,.1])

    def test_multiclass_probability_column_order(self):
        template=pd.DataFrame({'id':[2,1],'c':[0.,0.],'b':[0.,0.],'a':[0.,0.]})
        pred=[[.9,.05,.05],[.02,.08,.9]]
        r=create_submission(pred,self.test,template,'target','multiclass','roc_auc_ovr_macro',self.multi,['id'])
        self.assertEqual(list(r),list(template));self.assertEqual(r.c.tolist(),[.9,.05]);self.assertEqual(r.a.tolist(),[.02,.9])

    def test_explicit_multiclass_mapping(self):
        template=pd.DataFrame({'id':[1,2],'p_c':[0.,0.],'p_b':[0.,0.],'p_a':[0.,0.]})
        p=[[.9,.05,.05],[.02,.08,.9]]
        with self.assertRaisesRegex(ValueError,'PROBABILITY_COLUMNS'):
            create_submission(p,self.test,template,'target','multiclass','roc_auc_ovr_macro',self.multi,['id'])
        r=create_submission(p,self.test,template,'target','multiclass','roc_auc_ovr_macro',self.multi,['id'],probability_columns=['p_a','p_b','p_c'])
        self.assertEqual(r.p_a.tolist(),[.9,.02])

    def test_regression(self):
        r=create_submission([2.,-3.],self.test,pd.DataFrame({'id':[2,1],'amount':[0,0]}),'target','regression','rmse',None,['id'])
        self.assertEqual(r.amount.tolist(),[-3.,2.])

    def test_ambiguous_template_or_bad_probabilities_rejected(self):
        for temp in (pd.DataFrame({'id':[1,3],'target':[0,0]}),pd.DataFrame({'id':[1,1],'target':[0,0]}),pd.DataFrame({'id':[1,2],'a':[0,0],'b':[0,0]})):
            with self.subTest(template=temp.to_dict()),self.assertRaises(ValueError):
                create_submission([.2,.8],self.test,temp,'target','binary','roc_auc',self.enc,['id'])
        with self.assertRaisesRegex(ValueError,'Invalid class probabilities'):
            create_submission([.2,1.1],self.test,None,'target','binary','roc_auc',self.enc,['id'])

    def test_idless_template_requires_explicit_opt_in(self):
        temp=pd.DataFrame({'target':[0,0]})
        with self.assertRaisesRegex(ValueError,'opt-in'):
            create_submission([.2,.9],self.test,temp,'target','binary','roc_auc',self.enc,[])
        r=create_submission([.2,.9],self.test,temp,'target','binary','roc_auc',self.enc,[],allow_positional=True)
        self.assertEqual(r.target.tolist(),[.2,.9])


if __name__ == '__main__':
    unittest.main()
