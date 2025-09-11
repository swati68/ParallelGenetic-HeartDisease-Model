#include <bits/stdc++.h>
#include<unistd.h>
#include<mpi.h>
#include<omp.h>
#include<mlpack/core.hpp>
#include <mlpack/prereqs.hpp>
#include <mlpack/core/data/split_data.hpp>
#include <mlpack/core/math/random.hpp>
#include<iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <map>
#include<time.h>
//to compile the code (mpicc Tog.cpp -o Tog.out -larmadillo -lmlpack -lboost_serialization -lstdc++ -fopenmp)
//each row is stored as column in mat

using namespace std;
using namespace mlpack;
using namespace arma;
using namespace mlpack::data;
using namespace mlpack::math;

void fitness_func(int rules[][13],arma::mat T1,double *fit,int n)
{
	int i,j;
	int r= T1.n_cols;
	int c=T1.n_rows;
	for(i=0;i<n;i++)
	{
		int m=0;
		int n1=0;
		int c1=0;
		for(j=0;j<r;j++)
		{
			if(rules[i][12]==T1(T1.n_rows-1,j))
			{
				int flag=-1;
				c1++;
				for(int k=0;k<12;k++)
				{
					if(rules[i][k]==-1)
					{
						continue;
					}
					else
					{
						if(rules[i][k]==T1(k,j))
						{
							flag=1;
						}
						else
						{
							flag=-1;
						}
					}
				}
				if(flag==1)
					m++;
				else
					n1++;
			}
		}
		double f;
		if(c1==0)
		{
			f=0.0;
		}
		else
		{
			f = ((double(m)-double(n1))/double(c1))+(1.0/13.0);
		}
			fit[i] = f;
	}
}
int gen_acc(int rules[][13],arma::mat T2,int n){
	int r= T2.n_cols;
	int c=T2.n_rows;
	int m=0;//correct rows
	for(int i=0;i<r;i++){
		int flag=-1;
		for(int j=0;j<n;j++){
			if(rules[j][12]==T2(T2.n_rows-1,i)){
				for(int k=0;k<12;k++)
				{
					if(rules[i][k]==-1)
					{
						continue;
					}
					else
					{
						if(rules[j][k]==T2(k,i))
						{
							flag=1;
						}
						else
						{
							flag=-1;
						}
					}
				}
				if(flag==1)
				{
					m++;
					break;
					}
		    }
		}
	}
	return m;
}
//the index of two rules with highest fitness value is determined
void find_parent(double fit[],int &a1,int &a2,int nrules)
{
	double larg1 = fit[0];
	a1=0;
	double larg2 = fit[1];
	a2=1;
	double temp;
	int x;
	if(larg1<larg2)
	{
			temp = larg1;
			larg1 = larg2;
			larg2 = temp;
			x = a1;
			a2=a1;
			a1=x;
	}

	for(int i=2;i<nrules;i++)
	{
		if(fit[i]>larg1)
		{
			larg2=larg1;
			a2=a1;
			larg1 = fit[i];
			a1=i;
		}
		else if(fit[i]>larg2 and fit[i]!=larg1)
		{
			larg2 = fit[i];
			a2 = i;
		}
	}
}

//function for encryption of rules in 3 bits
void encrypt(int parents[2][13], int (*enc_parents)[130])
{
	int i,j,k;
	for(i=0;i<2;i++)
	{
		for(j=0;j<13;j++)
		{
			int num=parents[i][j];
			if(num==-1)
			{
				enc_parents[i][9-9+(j*10)]=-1;
				enc_parents[i][9-8+(j*10)]=-1;
				enc_parents[i][9-7+(j*10)]=-1;
				enc_parents[i][9-6+(j*10)]=-1;
				enc_parents[i][9-5+(j*10)]=-1;
				enc_parents[i][9-4+(j*10)]=-1;
				enc_parents[i][9-3+(j*10)]=-1;
				enc_parents[i][9-2+(j*10)]=-1;
				enc_parents[i][9-1+(j*10)]=-1;
				enc_parents[i][9-0+(j*10)]=-1;
			}
			else{
			for(k=9;k>=0;k--)
			{
				int x=num>>k;
				if(x&1)
				{
					enc_parents[i][9-k+(j*10)]=1;
				}
				else
				{
					enc_parents[i][9-k+(j*10)]=0;
				}
			}
			}
		}
	}
}

//function for decryption of rules
void decrypt(int enc_parents[2][130], int (*offspring)[13])
{
	int i,j;
	for(i=0;i<2;i++)
	{
		int k=0;
		for(j=0;j<130;j+=10)
		{
			string s = to_string(enc_parents[i][j])+to_string(enc_parents[i][j+1])+to_string(enc_parents[i][j+2])+to_string(enc_parents[i][j+3])+to_string(enc_parents[i][j+4])+to_string(enc_parents[i][j+5])+to_string(enc_parents[i][j+6])+to_string(enc_parents[i][j+7])+to_string(enc_parents[i][j+8])+to_string(enc_parents[i][j+9]);
			//int x=stoi(s);
			if(s!="-1-1-1-1-1-1-1-1-1-1"){
			offspring[i][k]=stoi(s,0,2);
			k++;}
			else{
			offspring[i][k]=-1;
			k++;
			}
			//printf("%d ",x);
		}
		//printf("\n");
	}
}


//function for two point crossover and single point mutation
void crossover(int (*enc_parents)[130],int rank)
{
	srand(rank);
	int p1 = ((rand()%(11-0+1))+0)*10;
	int p2 = ((rand()%(12-1+1))+1)*10;
	int i,j;
	if(p1>p2)
	{
		int temp = p1;
		p1=p2;
		p2=temp;
	}
	p2=p2+10;
	//printf("%d %d\n",p1,p2);
	for(i=p1;i<p2;i++)
	{
		int x = enc_parents[0][i];
		enc_parents[0][i]=enc_parents[1][i];
		enc_parents[1][i] = x;
	}

	int mut1 = (rand()%(1-0+1))+0;
	int mut2 = ((rand()%(12-0+1))+0)*10;
	//printf("%d %d\n",mut1,mut2);
	for(i=mut2;i<mut2+10;i++)
	{
		if(enc_parents[mut1][i]==1)
		{
			enc_parents[mut1][i]=0;
		}
		else if(enc_parents[mut1][i]==0)
		{
			enc_parents[mut1][i]=1;
		}
		else if(enc_parents[mut1][i]==-1)
		{
			continue;
		}
	}

}

//function for finding the worst rule which can be replaced by offspring
void worstrule(double fit[],int &index,int nrules)
{
	int min=fit[0];
	index=0;
	for(int i=1;i<nrules;i++)
	{
		if(fit[i]<min)
		{
			min=fit[i];
			index=i;
		}
	}
}

//function for replacing bad rule with offspring
void replace(int (*rules)[13],int offspring[13],int index)
{
	int i;
	for(i=0;i<13;i++)
	{
		rules[index][i]=offspring[i];
	}
}


class Table {
	public:
		vector<string> attrName;
		vector<vector<string> > data;

		vector<vector<string> > attrValueList;
		void extractAttrValue() {
			attrValueList.resize(attrName.size());
			for(int j=0; j<attrName.size(); j++) {
				map<string, int> value;
				for(int i=0; i<data.size(); i++) {
					value[data[i][j]]=1;
				}

				for(auto iter=value.begin(); iter != value.end(); iter++) {
					attrValueList[j].push_back(iter->first);
				}
			}
		}
};

class Node {
	public:
		int criteriaAttrIndex;
		string attrValue;

		int treeIndex;
		bool isLeaf;
		string label;

		vector<int > children;

		Node() {
			isLeaf = false;
		}
};


class DecisionTre {
	public:
		Table initialTable;
		vector<Node> tree;
		int rules[2000][13];
		int nrules;
		DecisionTre(Table table){
			nrules = 0;
			initialTable = table;
			initialTable.extractAttrValue();
			for(int i=0;i<2000;i++){
			for(int j=0;j<13;j++){
			rules[i][j]=-1;}}
			Node root;
			root.treeIndex=0;
			tree.push_back(root);
			run(initialTable, 0);
			printTree(0, "");

			cout<< "\n<-- finish generating decision tree -->" << endl;
			cout<<"\nTotal number of rules generated: "<<nrules<<"\n";

		}
		string guess(vector<string> row) {
			string label = "";
			int leafNode = dfs(row, 0);
			if(leafNode == -1) {
				return "dfs failed";
			}
			label = tree[leafNode].label;
			return label;
		}

		int dfs(vector<string>& row, int here) {
			if(tree[here].isLeaf) {
				return here;
			}

			int criteriaAttrIndex = tree[here].criteriaAttrIndex;

			for(int i=0;i<tree[here].children.size(); i++) {
				int next = tree[here].children[i];

				if (row[criteriaAttrIndex] == tree[next].attrValue) {
					return dfs(row, next);
				}
			}
			return -1;
		}

		void run(Table table, int nodeIndex) {
			if(isLeafNode(table) == true) {
				tree[nodeIndex].isLeaf = true;
				tree[nodeIndex].label = table.data.back().back();
				return;
			}

			int selectedAttrIndex = getSelectedAttribute(table);

			map<string, vector<int> > attrValueMap;
			for(int i=0;i<table.data.size();i++) {
				attrValueMap[table.data[i][selectedAttrIndex]].push_back(i);
			}

			tree[nodeIndex].criteriaAttrIndex = selectedAttrIndex;

			pair<string, int> majority = getMajorityLabel(table);
			if((double)majority.second/table.data.size() > 0.8) {
				tree[nodeIndex].isLeaf = true;
				tree[nodeIndex].label = majority.first;
				return;
			}

			for(int i=0;i< initialTable.attrValueList[selectedAttrIndex].size(); i++) {
				string attrValue = initialTable.attrValueList[selectedAttrIndex][i];

				Table nextTable;
				vector<int> candi = attrValueMap[attrValue];
				for(int i=0;i<candi.size(); i++) {
					nextTable.data.push_back(table.data[candi[i]]);
				}

				Node nextNode;
				nextNode.attrValue = attrValue;
				nextNode.treeIndex = (int)tree.size();
				tree[nodeIndex].children.push_back(nextNode.treeIndex);
				tree.push_back(nextNode);

				// for empty table
				if(nextTable.data.size()==0) {
					nextNode.isLeaf = true;
					nextNode.label = getMajorityLabel(table).first;
					tree[nextNode.treeIndex] = nextNode;
				} else {
					run(nextTable, nextNode.treeIndex);
				}
			}
		}

		double getEstimatedError(double f, int N) {
			double z = 0.69;
			if(N==0) {
				cout << ":: getEstimatedError :: N is zero" << endl;
				exit(0);
			}
			return (f+z*z/(2*N)+z*sqrt(f/N-f*f/N+z*z/(4*N*N)))/(1+z*z/N);
		}

		pair<string, int> getMajorityLabel(Table table) {
			string majorLabel = "";
			int majorCount = 0;

			map<string, int> labelCount;
			for(int i=0;i< table.data.size(); i++) {
				labelCount[table.data[i].back()]++;

				if(labelCount[table.data[i].back()] > majorCount) {
					majorCount = labelCount[table.data[i].back()];
					majorLabel = table.data[i].back();
				}
			}

			return {majorLabel, majorCount};
		}


		bool isLeafNode(Table table) {
			for(int i=1;i < table.data.size();i++) {
				if(table.data[0].back() != table.data[i].back()) {
					return false;
				}
			}
			return true;
		}

		int getSelectedAttribute(Table table) {
			int maxAttrIndex = -1;
			double maxAttrValue = 0.0;

			// except label
			for(int i=0; i< initialTable.attrName.size()-1; i++) {
				if(maxAttrValue < getGainRatio(table, i)) {
					maxAttrValue = getGainRatio(table, i);
					maxAttrIndex = i;
				}
			}

			return maxAttrIndex;
		}

		double getGainRatio(Table table, int attrIndex) {
			return getGain(table, attrIndex)/getSplitInfoAttrD(table, attrIndex);
		}

		double getInfoD(Table table) {
			double ret = 0.0;

			int itemCount = (int)table.data.size();
			map<string, int> labelCount;

			for(int i=0;i<table.data.size();i++) {
				labelCount[table.data[i].back()]++;
			}

			for(auto iter=labelCount.begin(); iter != labelCount.end(); iter++) {
				double p = (double)iter->second/itemCount;

				ret += -1.0 * p * log(p)/log(2);
			}

			return ret;
		}

		double getInfoAttrD(Table table, int attrIndex) {
			double ret = 0.0;
			int itemCount = (int)table.data.size();

			map<string, vector<int> > attrValueMap;
			for(int i=0;i<table.data.size();i++) {
				attrValueMap[table.data[i][attrIndex]].push_back(i);
			}

			for(auto iter=attrValueMap.begin(); iter != attrValueMap.end(); iter++) {
				Table nextTable;
				for(int i=0;i<iter->second.size(); i++) {
					nextTable.data.push_back(table.data[iter->second[i]]);
				}
				int nextItemCount = (int)nextTable.data.size();

				ret += (double)nextItemCount/itemCount * getInfoD(nextTable);
			}

			return ret;
		}

		double getGain(Table table, int attrIndex) {
			return getInfoD(table)-getInfoAttrD(table, attrIndex);
		}

		double getSplitInfoAttrD(Table table, int attrIndex) {
			double ret = 0.0;

			int itemCount = (int)table.data.size();

			map<string, vector<int> > attrValueMap;
			for(int i=0;i<table.data.size();i++) {
				attrValueMap[table.data[i][attrIndex]].push_back(i);
			}

			for(auto iter=attrValueMap.begin(); iter != attrValueMap.end(); iter++) {
				Table nextTable;
				for(int i=0;i<iter->second.size(); i++) {
					nextTable.data.push_back(table.data[iter->second[i]]);
				}
				int nextItemCount = (int)nextTable.data.size();

				double d = (double)nextItemCount/itemCount;
				ret += -1.0 * d * log(d) / log(2);
			}

			return ret;
		}

		/*
		 * Enumerates through all the nodes of the tree and prints all the branches
		 */
		void printTree(int nodeIndex, string branch) {
			if (tree[nodeIndex].isLeaf == true){
				//cout << branch << "Label: " << tree[nodeIndex].label << "\n";
				rules[nrules][12]=stof(tree[nodeIndex].label);
				nrules++;}

			for(int i = 0; i < tree[nodeIndex].children.size(); i++) {
				int childIndex = tree[nodeIndex].children[i];

				string attributeName = initialTable.attrName[tree[nodeIndex].criteriaAttrIndex];
				string attributeValue = tree[childIndex].attrValue;
				rules[nrules][tree[nodeIndex].criteriaAttrIndex] = stof(tree[childIndex].attrValue);
				printTree(childIndex, branch + attributeName + " = " + attributeValue + ", ");
			}
		}
};

class InputReader {
	private:
		ifstream fin;
		Table table;
	public:
		InputReader(string filename) {
			fin.open(filename);
			if(!fin) {
				cout << filename << " file could not be opened\n";
				exit(0);
			}
			//cout<<"Parsing";
			parse();
		}
		void parse() {
			string str;
			bool isAttrName = true;
			while(!getline(fin, str).eof()){
				vector<string> row;
				int pre = 0;
				//cout<<"\nSize of string:"<<str.size();
				for(int i=0;i<str.size();i++){
					if(str[i] == '\t') {
						string col = str.substr(pre, i-pre);

						row.push_back(col);
						//cout<<"\n"<<col;
						pre = i+1;
						//cout<<"  Pre val:"<<pre;
					}
				}
				string col = str.substr(pre, str.size()-pre);
				//cout<<"\nFinal col:\n"<<col;
				row.push_back(col);

				if(isAttrName) {
					table.attrName = row;
					isAttrName = false;
				} else {
					table.data.push_back(row);
				}
			}
		}
		Table getTable() {
			return table;
		}
};

class OutputPrinter {
	private:
		ofstream fout;
	public:
		OutputPrinter(string filename) {
			fout.open(filename);
			if(!fout) {
				cout << filename << " file could not be opened\n";
				exit(0);
			}
		}

		string joinByTab(vector<string> row) {
			string ret = "";
			for(int i=0; i< row.size(); i++) {
				ret += row[i];
				if(i != row.size() -1) {
					ret += '\t';
				}
			}
			return ret;
		}

		void addLine(string str) {
			fout << str << endl;
		}
};


void DATA_SPLITTER(float x,arma::mat &E_train,arma::mat &E_test,arma::mat data)
{
	arma::mat data1=shuffle(data,1);
	arma::mat category={0,1,2,3,4};
	int count1=0,count2=0,count3=0,count4=0,count5=0;
	int r= data1.n_cols;
	for(int i=0;i<r;i++)
	{
		if(data1(data1.n_rows-1,i)==category(0))
		{
			count1++;
		}
		else if(data1(data1.n_rows-1,i)==category(1))
		{
			count2++;
		}
		else if(data1(data1.n_rows-1,i)==category(2))
		{
			count3++;
		}
		else if(data1(data1.n_rows-1,i)==category(3))
		{
			count4++;
		}
		else if(data1(data1.n_rows-1,i)==category(4))
		{
			count5++;
		}
	}
	//cout<<"Count of each class: "<<count1<<" "<<count2<<" "<<count3<<" "<<count4<<" "<<count5<<"\n";
	//cout<<x/100.0<<"\n";
	int c1=int(float(x/100)*count1);
	int c2=int(float(x/100)*count2);
	int c3=int(float(x/100)*count3);
	int c4=int(float(x/100)*count4);
	int c5=int(float(x/100)*count5);
	//cout<<"Number of rows of each class in E_train: "<<c1<<" "<<c2<<" "<<c3<<" "<<c4<<" "<<c5<<"\n";

	int a=0,b=0,c=0,d=0,e=0;
	int mat_count=0;
	int test_count=0;
	for(int i=0;i<r;i++)
	{
		if(data1(data1.n_rows-1,i)==category(0))
		{
			if(a<=c1)
            {
               E_train.insert_cols(mat_count,data1.col(i));
                mat_count++;
                a++;
            }
            else
            {
                E_test.insert_cols(test_count,data1.col(i));
                test_count++;
            }
		}
		if(data1(data1.n_rows-1,i)==category(1))
		{
			if(b<=c2)
            {
               E_train.insert_cols(mat_count,data1.col(i));
                mat_count++;
                b++;
            }
            else
            {
                E_test.insert_cols(test_count,data1.col(i));
                test_count++;
            }
		}
		if(data1(data1.n_rows-1,i)==category(2))
		{
			if(c<=c3)
            {
               E_train.insert_cols(mat_count,data1.col(i));
                mat_count++;
                c++;
            }
            else
            {
                E_test.insert_cols(test_count,data1.col(i));
                test_count++;
            }
		}
		if(data1(data1.n_rows-1,i)==category(3))
		{
			if(d<=c4)
            {
               E_train.insert_cols(mat_count,data1.col(i));
                mat_count++;
                d++;
            }
            else
            {
                E_test.insert_cols(test_count,data1.col(i));
                test_count++;
            }
		}
		if(data1(data1.n_rows-1,i)==category(4))
		{
			if(e<=c5)
            {
               E_train.insert_cols(mat_count,data1.col(i));
                mat_count++;
                e++;
            }
            else
            {
                E_test.insert_cols(test_count,data1.col(i));
                test_count++;
            }
		}
	}

	//cout<<E_train(0,42)<<"\n";
	//cout<<"Dimension of E_train: "<<size(E_train)<<"\n";
	//cout<<size(E_test)<<"\n";
}
int main(int argc,char **argv)
{
	int s=26;
	int d=10;
	float m,n;
	int N,rank;

	arma::mat data;

	MPI_Status status;
	MPI_Init(&argc,&argv);
	MPI_Comm_size(MPI_COMM_WORLD,&N);
	MPI_Comm_rank(MPI_COMM_WORLD,&rank);

	if(rank==0)
	{
		m=-999.0,n=-999.0;
		double A=0;
		for(int i=1;i<N;i++){
			double acc;
			float y;
			MPI_Recv(&acc,1,MPI_DOUBLE,i,1,MPI_COMM_WORLD,&status);
			MPI_Recv(&y,1,MPI_FLOAT,i,2,MPI_COMM_WORLD,&status);
			if(acc>A)
			{
				m=y;
				n=100-y;
				A=acc;
			}
		}
		cout<<"\nBest Ratio:"<<m<<":"<<n<<"\n";
		cout<<"\nBest Accuracy: "<<A<<"\n";
		for(int j=1;j<N;j++)
		MPI_Send(&n,1,MPI_FLOAT,j,3,MPI_COMM_WORLD);
		arma::mat matrix;
		data::Load("cleveland.csv",matrix,true);

		matrix.shed_col(0);

		int c = matrix.n_cols;
		int c1 = int((m/100.0)*c);
		c1++;
		int c2 = c-c1;
		double new_A=0;
		arma::mat final_E_Train(13,c1);
		arma::mat final_E_Test(13,c2);
		int final_rules[2000][13];
		int final_nrules;
		for(int k=1;k<N;k++)
        {
            double new_acc;
            arma::mat E_best(13,c1);
            arma::mat T_best(13,c2);
            int f_rules[2000][13];
            int n_rules;
            MPI_Recv(&new_acc,1,MPI_DOUBLE,k,4,MPI_COMM_WORLD,&status);
            MPI_Recv(E_best.begin(),E_best.size(),MPI_DOUBLE,k,5,MPI_COMM_WORLD,&status);
            MPI_Recv(T_best.begin(),T_best.size(),MPI_DOUBLE,k,6,MPI_COMM_WORLD,&status);
            MPI_Recv(&f_rules,2000*13,MPI_INT,k,7,MPI_COMM_WORLD,&status);
            MPI_Recv(&n_rules,1,MPI_INT,k,8,MPI_COMM_WORLD,&status);
            if(new_acc>new_A){
                new_A=new_acc;

                final_E_Train=E_best;
                final_E_Test = T_best;
                for(int i=0;i<n_rules;i++)
                {
                	for (int j=0;j<13;j++)
                	{
                		final_rules[i][j] = f_rules[i][j];
                	}
                }
                final_nrules = n_rules;
            }
        }
        cout<<"\n";
        cout<<"\nBest Accuracy:"<<new_A<<"\n";

				arma::mat T1;
				arma::mat T2;
				DATA_SPLITTER(15.0,T1,T2,final_E_Test);
				double fit[final_nrules];
				fitness_func(final_rules,T1,fit,final_nrules);
				int a1,a2;
				find_parent(fit,a1,a2,final_nrules);

				int parents[2][13];
				for(int i=0;i<13;i++)
				{
					parents[0][i] = final_rules[a1][i];
					parents[1][i] = final_rules[a2][i];
				}
				cout<<"\nParents are:\n";
				for(int i=0;i<2;i++)
				{
					for(int j=0;j<13;j++)
					{
						printf("%d ",parents[i][j]);
					}
					printf("\n");
				}

				int enc_parents[2][130];
				encrypt(parents,enc_parents);

				for(int i=1;i<N;i++)
				{
					MPI_Send(&enc_parents,2*130,MPI_INT,i,9,MPI_COMM_WORLD);
					MPI_Send(T1.begin(),T1.size(),MPI_DOUBLE,i,10,MPI_COMM_WORLD);
				}

				double off_fit=-999;
				int off_rule[13];
				for(int m=1;m<N;m++)
				{
					double fit_off;
					int rule_off[13];
					MPI_Recv(&fit_off,1,MPI_DOUBLE,m,11,MPI_COMM_WORLD,&status);
					MPI_Recv(&rule_off,13,MPI_INT,m,12,MPI_COMM_WORLD,&status);
					if(fit_off>off_fit)
					{
						off_fit=fit_off;
						for(int j=0;j<13;j++)
						{
							off_rule[j]=rule_off[j];
						}
					}
				}

				int index;
				worstrule(fit,index,final_nrules);
				if(fit[index]<off_fit){
				replace(final_rules,off_rule,index);}
				cout<<"Final Rules are:\n";
				for(int i=0;i<6;i++)
				{
					for(int j=0;j<13;j++)
					{
						cout<<final_rules[i][j]<<" ";
					}
					cout<<"\n";
				}
				int fin_acc = gen_acc(final_rules,T2,final_nrules);
				cout<<"\nFinal Accuracy: "<<(double)fin_acc/T2.n_cols<<"\n";
	}
	else
	{
		arma::mat E_Train;
		arma::mat E_Test;
		arma::Row<size_t> train_lab;
		arma::Row<size_t> test_lab;
		arma::mat matrix;
		float x;
		double A;

		data::Load("cleveland.csv",matrix,true);

		matrix.shed_col(0);

		x=float(s+(d*rank));
		if(x>100)x=x-100;
		DATA_SPLITTER(x,E_Train,E_Test,matrix);

		string tr1 = "tr1";
  		string te1 = "te1";
  		string re1 = "re1";
  		string ans1 = "ans1";
		ifstream file1;
		file1.open("cleveland.csv");
		string line1;
		getline(file1,line1);
		file1.close();
		ofstream myfile1;
		tr1.append(to_string(rank));
		myfile1.open(tr1.append(".txt"));

  vector <string> tokens1;

    // stringstream class check1
  stringstream check(line1);

  string intermediate1;

    // Tokenizing w.r.t. space ','
  while(getline(check, intermediate1, ','))
  {
      tokens1.push_back(intermediate1);
  }

  // Printing the token vector
  for(int i = 0; i < tokens1.size()-1; i++)
        myfile1 << tokens1[i] << '\t';
  myfile1<<tokens1[tokens1.size()-1];

	int r=E_Train.n_rows;
	int c=E_Train.n_cols;
	for(int i=0;i<c;i++)
	{	myfile1<<"\n";
		for(int j=0;j<(r-1);j++)
		{

			myfile1<<E_Train(j,i)<<"\t";

		}

		myfile1<<E_Train((r-1),i);

	}
	myfile1.close();

	//for test data
	//ofstream myfile;
		te1.append(to_string(rank));
		myfile1.open(te1.append(".txt"));
  // Printing the token vector
  for(int i = 0; i < tokens1.size()-2; i++)
        myfile1 << tokens1[i] << '\t';
  myfile1<<tokens1[tokens1.size()-2];
	r=E_Test.n_rows;
	c=E_Test.n_cols;
	for(int i=0;i<c;i++)
	{	myfile1<<"\n";
		for(int j=0;j<(r-2);j++)
		{

			myfile1<<E_Test(j,i)<<"\t";

		}

		myfile1<<E_Test((r-2),i);

	}
	myfile1.close();

	//for answer data
	//ofstream myfile;
	ans1.append(to_string(rank));
		myfile1.open(ans1.append(".txt"));
  // Printing the token vector
  for(int i = 0; i < tokens1.size()-1; i++)
        myfile1 << tokens1[i] << '\t';
    myfile1<<tokens1[tokens1.size()-1];

	r=E_Test.n_rows;
	c=E_Test.n_cols;
	for(int i=0;i<c;i++)
	{	myfile1<<"\n";
		for(int j=0;j<(r-1);j++)
		{

			myfile1<<E_Test(j,i)<<"\t";

		}

		myfile1<<E_Test((r-1),i);

	}
	myfile1.close();

  	//the decision tree calls

  	InputReader trainInputReader1(tr1);
	DecisionTre decisionTree1(trainInputReader1.getTable());
	InputReader testInputReader1(te1);
	Table test1 = testInputReader1.getTable();

	re1.append(to_string(rank));
	re1.append(".txt");
	OutputPrinter outputPrinter1(re1);
	outputPrinter1.addLine(outputPrinter1.joinByTab(test1.attrName));
	for(int i=0;i < test1.data.size(); i++) {
		vector<string> result = test1.data[i];
		result.push_back(decisionTree1.guess(test1.data[i]));
		outputPrinter1.addLine(outputPrinter1.joinByTab(result));
	}


	InputReader answerInputReader1(ans1);
	   Table answer1 = answerInputReader1.getTable();
	   int totalCount1 = (int)answer1.data.size();
	   int hitCount1 = 0;
	   for(int i=0;i < test1.data.size(); i++) {
	   if(answer1.data[i].back() == decisionTree1.guess(test1.data[i])) {
	   hitCount1++;
	   }
	   }
	   A=(double)hitCount1/totalCount1;

		cout<<"\nProcess:"<<rank<<" Accuracy:"<<A<<" Ratio:"<<x;


		MPI_Send(&A,1,MPI_DOUBLE,0,1,MPI_COMM_WORLD);
		MPI_Send(&x,1,MPI_FLOAT,0,2,MPI_COMM_WORLD);
		//Finding optimal training and test set based on the best ratio
		float opt;
		MPI_Recv(&opt,1,MPI_FLOAT,0,3,MPI_COMM_WORLD,&status);
		arma::mat E_Train_best;
		arma::mat E_Test_best;
		arma::Row<size_t> train_lab_best;
		arma::Row<size_t> test_lab_best;
		arma::mat trl_best;
		arma::mat tel_best;

        double A_opt;
		data::Load("cleveland.csv",matrix,true);

		matrix.shed_col(0);
		math::RandomSeed(rank);
		Split(matrix,E_Train_best,E_Test_best,opt/100);
		//for train data
		string tr = "tr";
  		string te = "te";
  		string re = "re";
  		string ans = "ans";
		ifstream file;
		file.open("cleveland.csv");
		string line;
		getline(file,line);
		file.close();
		ofstream myfile;
		tr.append(to_string(rank));
		myfile.open(tr.append(".txt"));

  vector <string> tokens;

    // stringstream class check1
  stringstream check1(line);

  string intermediate;

    // Tokenizing w.r.t. space ','
  while(getline(check1, intermediate, ','))
  {
      tokens.push_back(intermediate);
  }

  // Printing the token vector
  for(int i = 0; i < tokens.size()-1; i++)
        myfile << tokens[i] << '\t';
  myfile<<tokens[tokens.size()-1];

	r=E_Train_best.n_rows;
	c=E_Train_best.n_cols;
	for(int i=0;i<c;i++)
	{	myfile<<"\n";
		for(int j=0;j<(r-1);j++)
		{

			myfile<<E_Train_best(j,i)<<"\t";

		}

		myfile<<E_Train_best((r-1),i);

	}
	myfile.close();

	//for test data
	//ofstream myfile;
		te.append(to_string(rank));
		myfile.open(te.append(".txt"));
  // Printing the token vector
  for(int i = 0; i < tokens.size()-2; i++)
        myfile << tokens[i] << '\t';
  myfile<<tokens[tokens.size()-2];
	r=E_Test_best.n_rows;
	c=E_Test_best.n_cols;
	for(int i=0;i<c;i++)
	{	myfile<<"\n";
		for(int j=0;j<(r-2);j++)
		{

			myfile<<E_Test_best(j,i)<<"\t";

		}

		myfile<<E_Test_best((r-2),i);

	}
	myfile.close();

	//for answer data
	//ofstream myfile;
	ans.append(to_string(rank));
		myfile.open(ans.append(".txt"));
  // Printing the token vector
  for(int i = 0; i < tokens.size()-1; i++)
        myfile << tokens[i] << '\t';
    myfile<<tokens[tokens.size()-1];

	r=E_Test_best.n_rows;
	c=E_Test_best.n_cols;
	for(int i=0;i<c;i++)
	{	myfile<<"\n";
		for(int j=0;j<(r-1);j++)
		{

			myfile<<E_Test_best(j,i)<<"\t";

		}

		myfile<<E_Test_best((r-1),i);

	}
	myfile.close();

  	//the decision tree calls

  	InputReader trainInputReader(tr);
	DecisionTre decisionTree(trainInputReader.getTable());
	InputReader testInputReader(te);
	Table test = testInputReader.getTable();

	re.append(to_string(rank));
	re.append(".txt");
	OutputPrinter outputPrinter(re);
	outputPrinter.addLine(outputPrinter.joinByTab(test.attrName));
	for(int i=0;i < test.data.size(); i++) {
		vector<string> result = test.data[i];
		result.push_back(decisionTree.guess(test.data[i]));
		outputPrinter.addLine(outputPrinter.joinByTab(result));
	}


	InputReader answerInputReader(ans);
	   Table answer = answerInputReader.getTable();
	   int totalCount = (int)answer.data.size();
	   int hitCount = 0;
	   for(int i=0;i < test.data.size(); i++) {
	   if(answer.data[i].back() == decisionTree.guess(test.data[i])) {
	   hitCount++;
	   }
	   }
	   A_opt=(double)hitCount/totalCount;
	   cout <<"Process "<<rank<< " Accuracy: " << A_opt;


		MPI_Send(&A_opt,1,MPI_DOUBLE,0,4,MPI_COMM_WORLD);
		MPI_Send(E_Train_best.begin(),E_Train_best.size(),MPI_DOUBLE,0,5,MPI_COMM_WORLD);
		MPI_Send(E_Test_best.begin(),E_Test_best.size(),MPI_DOUBLE,0,6,MPI_COMM_WORLD);
		MPI_Send(&decisionTree.rules,2000*13,MPI_INT,0,7,MPI_COMM_WORLD);
		MPI_Send(&decisionTree.nrules,1,MPI_INT,0,8,MPI_COMM_WORLD);
		int parent[2][130];
		arma::mat T1(13,300);
		MPI_Recv(&parent,2*130,MPI_INT,0,9,MPI_COMM_WORLD,&status);
		MPI_Recv(T1.begin(),T1.size(),MPI_DOUBLE,0,10,MPI_COMM_WORLD,&status);

		crossover(parent,rank);
		int offspring[2][13];
		decrypt(parent,offspring);
		cout<<"\nOffspring from process "<<rank<<"\n";
		for(int i=0;i<2;i++)
		{
			for(int j=0;j<13;j++)
			{
				printf("%d ",offspring[i][j]);
			}
			printf("\n");
		}

		double ofit[2];
		fitness_func(offspring,T1,ofit,2);
		double final_fit;
		int final_off[13];
		if(ofit[0]>ofit[1])
		{
			final_fit=ofit[0];
			for(int j=0;j<13;j++)
			{
				final_off[j]=offspring[0][j];
			}
		}
		else
		{
			final_fit=ofit[1];
			for(int j=0;j<13;j++)
			{
				final_off[j]=offspring[1][j];
			}
		}

		MPI_Send(&final_fit,1,MPI_DOUBLE,0,11,MPI_COMM_WORLD);
		MPI_Send(&final_off,13,MPI_INT,0,12,MPI_COMM_WORLD);

	}

	MPI_Finalize();
	return 0;
}


